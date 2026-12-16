{
  description = "ppafm dev shell: runs the checkout in place, no pip install";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = {nixpkgs, ...}: let
    forAllSystems = nixpkgs.lib.genAttrs ["x86_64-linux" "aarch64-linux"];
  in {
    devShells = forAllSystems (system: let
      pkgs = nixpkgs.legacyPackages.${system};
    in {
      default = pkgs.mkShell {
        packages = [
          pkgs.gnumake
          (pkgs.python3.withPackages (ps: [
            ps.matplotlib
            ps.numpy
            ps.pydantic
            ps.toml
            ps.pytest
          ]))
        ];
        # Build the C++ libraries once with `make -C ppafm/cpp`, then run from
        # the repo root or anywhere below it.
        shellHook = ''
          export PYTHONPATH="$(git rev-parse --show-toplevel)''${PYTHONPATH:+:$PYTHONPATH}"
        '';
      };
    });
  };
}
