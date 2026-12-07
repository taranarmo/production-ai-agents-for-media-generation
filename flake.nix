{
  description = "Dev environment for Production AI Agents for Generative Media (Nebius CLI + uv + AWS CLI)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      version = "0.12.316";
      sources = {
        x86_64-linux = {
          url = "https://artifacts.nebius.cloud/cli/release/${version}/linux/x86_64/nebius";
          hash = "sha256-R3heKW+EUb0S+3rZvqknNLwsk9+F+iAaDTQG8z93iGc=";
        };
      };

      forSystem = system:
        let
          pkgs = import nixpkgs { inherit system; };
          nebius-cli = pkgs.stdenvNoCC.mkDerivation {
            pname = "nebius-cli";
            inherit version;

            src = pkgs.fetchurl sources.${system};

            dontUnpack = true;
            dontBuild = true;
            dontStrip = true;

            nativeBuildInputs = [ pkgs.installShellFiles ];

            installPhase = ''
              runHook preInstall
              install -Dm755 "$src" "$out/bin/nebius"
              export HOME="$TMPDIR"
              installShellCompletion --cmd nebius \
                --bash <("$out/bin/nebius" completion bash) \
                --zsh <("$out/bin/nebius" completion zsh)
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "Nebius AI Cloud CLI";
              homepage = "https://docs.nebius.com/cli";
              mainProgram = "nebius";
              platforms = builtins.attrNames sources;
            };
          };
        in
        {
          packages = {
            inherit nebius-cli;
            default = nebius-cli;
          };

          devShells.default = pkgs.mkShell {
            packages = [
              nebius-cli
              pkgs.uv
              pkgs.python313
              pkgs.awscli2
              pkgs.jq
              pkgs.curl
              pkgs.cacert
              pkgs.zsh
            ];

            shellHook = ''
              export FPATH="${nebius-cli}/share/zsh/site-functions''${FPATH:+:$FPATH}"
              echo "Nebius dev environment ready:"
              echo "  nebius $(nebius version)"
              echo "  $(uv --version)"
              echo "  $(aws --version 2>&1)"
              if [[ $- == *i* ]] && [ -z "''${DIRENV_IN_ENVRC:-}" ] && [ -z "''${IN_NIX_ZSH:-}" ]; then
                export IN_NIX_ZSH=1
                export SHELL="${pkgs.zsh}/bin/zsh"
                exec "${pkgs.zsh}/bin/zsh"
              fi
            '';
          };
        };

      x86_64 = forSystem "x86_64-linux";
    in
    {
      packages.x86_64-linux = x86_64.packages;
      devShells.x86_64-linux = x86_64.devShells;
    };
}
