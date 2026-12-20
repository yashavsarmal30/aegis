{
  pkgs,
  inputs,
  src,
  version,
  aegis-ui,
}:
let
  lib = pkgs.lib;

  # Aegis AI requires Go 1.26 (go.mod/go.work). Force Go 1.26 for buildGoModule.
  buildGoModule = pkgs.callPackage "${inputs.nixpkgs}/pkgs/build-support/go/module.nix" {
    go = pkgs.go_1_26 or pkgs.go;
  };

  transportsLocalReplaces = ''
    if [ -f transports/go.mod ]; then
      cat >> transports/go.mod <<'EOF'

    replace github.com/aegis-ai/ai-security/core => ../core
    replace github.com/aegis-ai/ai-security/framework => ../framework
    replace github.com/aegis-ai/ai-security/plugins/governance => ../plugins/governance
    replace github.com/aegis-ai/ai-security/plugins/litellmcompat => ../plugins/litellmcompat
    replace github.com/aegis-ai/ai-security/plugins/logging => ../plugins/logging
    replace github.com/aegis-ai/ai-security/plugins/otel => ../plugins/otel
    replace github.com/aegis-ai/ai-security/plugins/semanticcache => ../plugins/semanticcache
    replace github.com/aegis-ai/ai-security/plugins/telemetry => ../plugins/telemetry
    EOF
    fi
  '';
in
buildGoModule {
  pname = "aegis-http";
  inherit version;
  inherit src;

  modRoot = "transports";
  subPackages = [ "aegis-http" ];
  vendorHash = "sha256-Ck1cwv/DYI9EXmp7U2ZSNXlU+Qok8BFn5bcN1Pv7Nmc=";

  doCheck = false;

  overrideModAttrs = final: prev: {
    postPatch = (prev.postPatch or "") + transportsLocalReplaces;
  };

  env = {
    CGO_ENABLED = "1";
  };

  nativeBuildInputs = with pkgs; [
    pkg-config
    gcc
  ];
  buildInputs = [ pkgs.sqlite ];

  postPatch = transportsLocalReplaces;

  preBuild = ''
    # Provide UI assets for //go:embed all:ui
    rm -rf aegis-http/ui
    mkdir -p aegis-http/ui
    if [ -d "${aegis-ui}/ui" ]; then
      cp -R --no-preserve=mode,ownership,timestamps "${aegis-ui}/ui/." aegis-http/ui/
    else
      printf '%s\n' '<!doctype html><meta charset="utf-8"><title>Aegis AI</title>' > aegis-http/ui/index.html
    fi
  '';

  ldflags = [
    "-s"
    "-w"
    "-X main.Version=${version}"
  ];

  meta = {
    mainProgram = "aegis-http";
    description = "Aegis AI HTTP gateway";
    homepage = "https://github.com/aegis-ai/ai-security";
    license = lib.licenses.asl20;
  };
}