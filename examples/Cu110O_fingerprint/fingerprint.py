#!/usr/bin/env python3
"""
Simulated tip "fingerprint" on Cu(110)-p(2x1)O.

With the feedback off, the tip scans back and forth along one Cu-O added row and is lowered every few lines,
so the image shows df(x, z) with the slow axis being the approach.

The slab is an idealised geometry with guessed point charges, not a DFT result. Good for a qualitative look only.
Axes: x = [001] along the added rows, y = [1-10] across them, z = 0 at the added-row Cu atoms.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppafm import common, cpp_utils
from ppafm.HighLevel import computeELFF_pointCharge, computeLJ, perform_relaxation

A_CU = 3.615  # [A] lattice constant, also the Cu-O-Cu period along the row
D_ROW = 2 * A_CU / np.sqrt(2)  # [A] distance between added rows
D_LAYER = A_CU / np.sqrt(8)  # [A] bulk (110) layer spacing
D_12 = 1.64  # [A] added row to first full Cu layer (expanded with respect to the bulk)
H_O = 0.04  # [A] height of O above the added-row Cu
NX, NY = 2, 1  # force field grid in units of the p(2x1) cell, it wraps around periodically
NX_SCAN = 6  # length of the scan line in Cu-O-Cu periods
Z_TIP = 4.0  # [A] distance from the tip base to the probe atom

# Lennard-Jones (R [A], epsilon [eV]) of Cu. The ppafm default is a van der Waals radius that is larger than that of O by 0.6 A,
# so Pauli repulsion alone makes Cu bright. The UFF value (Rappe et al., JACS 114, 10024 (1992)) is closer to O.
CU_LJ = {"uff": (1.7475, 0.000217), "ppafm": (2.23, 0.01)}

# Tip models. Stiffness in N/m, charge in e.
TIPS = {
    "CuOx tip": {"klat": 160.0, "krad": 270.0, "charge": -0.3},
    "CO tip": {"klat": 0.5, "krad": 20.0, "charge": -0.05},
}


def write_slab(path, q_o, n_layers=4):
    """Write the slab with per-atom charges. Every O(-q) is balanced by its added-row Cu(+q)."""
    atoms = []
    for i in range(NX):
        for j in range(NY):
            x, y = i * A_CU, (j + 0.5) * D_ROW
            atoms.append(("Cu", x, y, 0.0, q_o))
            atoms.append(("O", x + A_CU / 2, y, H_O, -q_o))
            for n in range(n_layers):
                shift = (n + 1) % 2  # ABAB stacking
                z = -D_12 - n * D_LAYER
                for k in range(2):
                    atoms.append(("Cu", x + shift * A_CU / 2, y + (k + shift / 2) * D_ROW / 2, z, 0.0))
    with open(path, "w") as f:
        f.write(f"{len(atoms)}\nCu(110)-p(2x1)O, x=[001], y=[1-10]\n")
        for e, x, y, z, q in atoms:
            f.write(f"{e} {x:.5f} {y:.5f} {z:.5f} {q:.3f}\n")


def write_species(path, cu):
    """Copy the default atom types with the Cu line replaced."""
    lines = (cpp_utils.PACKAGE_PATH / "defaults" / "atomtypes.ini").read_text().splitlines()
    lines = [f"{cu[0]} {cu[1]} 1.80 29 Cu" if line.split()[3:5] == ["29", "Cu"] else line for line in lines]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def make_parameters(z_min, z_max, amplitude):
    """z_min and z_max are the limits of the closest approach of the probe atom."""
    p = common.PpafmParameters()
    p.gridA = [NX * A_CU, 0.0, 0.0]
    p.gridB = [0.0, NY * D_ROW, 0.0]
    p.gridC = [0.0, 0.0, 9.0]
    p.gridN = [-1, -1, -1]
    common.autoGridN(p)
    p.nPBC = [6, 5, 1]
    p.probeType = "8"
    p.r0Probe = [0.0, 0.0, Z_TIP]
    p.Amplitude = 2 * amplitude  # ppafm uses the peak-to-peak amplitude
    dz = 0.05
    p.scanStep = [A_CU / 40, D_ROW / 40, dz]
    p.scanMin = [0.0, 0.0, z_min + Z_TIP]
    p.scanMax = [NX_SCAN * A_CU, D_ROW, z_max + p.Amplitude + Z_TIP]
    return p


def simulate(slab, species, tip, p):
    """Return x, y, closest-approach height z, df(x, y, z) and the lateral displacement of the probe at closest approach."""
    p = p.model_copy(deep=True)
    p.stiffness = [tip["klat"], tip["klat"], tip["krad"]]
    p.charge = tip["charge"]
    ff_lj, _, _, lvec = computeLJ(slab, species, parameters=p)
    ff_el, _, _, _ = computeELFF_pointCharge(slab, parameters=p)
    fz, _, disp, _ = perform_relaxation(lvec, ff_lj, FFel=ff_el, bPPdisp=True, parameters=p)
    x, y, z, _ = common.prepareScanGrids(p)
    dz = p.scanStep[2]
    df = common.Fz2df(fz, dz=dz, k0=p.kCantilever, f0=p.f0Cantilever, amplitude=p.Amplitude)
    n = df.shape[2]
    return x, y, z[:n] - Z_TIP, df, np.hypot(disp[:, :, :n, 0], disp[:, :, :n, 1])


def approach(z_start, z_end, n_lines, lines_per_step):
    """Height of every scan line. lines_per_step=1 is a gradual approach."""
    steps = np.arange(n_lines) // lines_per_step
    return z_start + (z_end - z_start) * steps / steps[-1]


def fingerprint(z, df_xz, heights):
    return np.array([[np.interp(h, z, col) for col in df_xz] for h in heights])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q-o", type=float, default=0.8, help="Charge transferred from each added-row Cu to O [e]")
    ap.add_argument("--q-tip", type=float, help="Override the charge of the CuOx tip [e]")
    ap.add_argument("--cu-lj", choices=CU_LJ, default="uff", help="Lennard-Jones parameters of Cu")
    ap.add_argument("--z-start", type=float, default=5.0, help="First (highest) closest-approach height [A]")
    ap.add_argument("--z-end", type=float, default=3.0, help="Last (lowest) closest-approach height [A]")
    ap.add_argument("--amplitude", type=float, default=0.5, help="Oscillation amplitude, zero to peak [A]")
    ap.add_argument("--lines", type=int, default=120, help="Number of scan lines")
    ap.add_argument("--lines-per-step", type=int, default=10, help="Lines scanned before each approach step")
    ap.add_argument("-o", "--output", default="fingerprint.png")
    args = ap.parse_args()
    if args.q_tip is not None:
        TIPS["CuOx tip"]["charge"] = args.q_tip

    slab = "Cu110_p2x1O.xyz"
    write_slab(slab, args.q_o)
    species = "atomtypes.ini"
    write_species(species, CU_LJ[args.cu_lj])
    p = make_parameters(args.z_end, args.z_start, args.amplitude)

    modes = {"gradual approach": 1, f"{args.lines_per_step} lines per step": args.lines_per_step}
    fig, axes = plt.subplots(len(TIPS), 3, figsize=(13, 4.2 * len(TIPS)), layout="constrained")
    for row, (name, tip) in zip(axes, TIPS.items()):
        x, y, z, df, disp = simulate(slab, species, tip, p)
        iy = np.argmin(abs(y - 0.5 * D_ROW))
        i_cu, i_o = np.argmin(abs(x - 3 * A_CU)), np.argmin(abs(x - 3.5 * A_CU))
        print(f"\n{name}: klat={tip['klat']} N/m, q={tip['charge']} e, largest lateral probe displacement on the row {disp[:, iy].max():.3f} A")
        print("   z [A]   df(Cu) [Hz]   df(O) [Hz]")
        for h in np.arange(args.z_start, args.z_end - 1e-6, -0.2):
            print(f"   {h:5.2f}   {np.interp(h, z, df[i_cu, iy]):9.2f}   {np.interp(h, z, df[i_o, iy]):9.2f}")
        for ax, (mode, n) in zip(row, modes.items()):
            heights = approach(args.z_start, args.z_end, args.lines, n)
            img = fingerprint(z, df[:, iy], heights)
            im = ax.imshow(img, cmap="gray", aspect="auto", origin="upper", extent=(x[0], x[-1], args.lines, 0), interpolation="nearest")
            fig.colorbar(im, ax=ax, label="Δf [Hz]")
            ticks = np.linspace(0, args.lines - 1, 6).astype(int)
            ax.set_yticks(ticks + 0.5, [f"{t + 1}  ({heights[t]:.1f} Å)" for t in ticks])
            ax.set(title=f"{name}, {mode}", xlabel="x along the row, [001] [Å]", ylabel="scan line (closest approach)")
            for i in range(NX_SCAN):
                ax.annotate("Cu", (i * A_CU, 1), xycoords=("data", "axes fraction"), xytext=(0, -10), textcoords="offset points", color="C1", ha="center", fontsize=8)
                ax.annotate("O", ((i + 0.5) * A_CU, 1), xycoords=("data", "axes fraction"), xytext=(0, -10), textcoords="offset points", color="C3", ha="center", fontsize=8)
        ax = row[2]
        ax.plot(z, df[i_cu, iy], color="C1", label="above Cu")
        ax.plot(z, df[i_o, iy], color="C3", label="above O")
        ax.set(title=f"{name}, Δf(z)", xlabel="closest approach z [Å]", ylabel="Δf [Hz]")
        ax.legend(frameon=False)
    fig.suptitle(f"Simulated fingerprint on Cu(110)-p(2x1)O (point charges ±{args.q_o} e, A = {args.amplitude} Å)")
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
