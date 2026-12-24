#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-0.1.0}"
ARCH="${2:-amd64}"
BIN_DIR="${3:-target/release}"
OUT_DIR="${4:-dist}"

PKG_NAME="electron_${VERSION}_${ARCH}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/DEBIAN" "$STAGE/usr/bin" "$STAGE/usr/lib/systemd/user" "$STAGE/usr/share/doc/electron"

install -m 0755 "$BIN_DIR/electron" "$STAGE/usr/bin/electron"
install -m 0755 "$BIN_DIR/electron-serve" "$STAGE/usr/bin/electron-serve"
install -m 0755 "$BIN_DIR/electron-bench" "$STAGE/usr/bin/electron-bench"
install -m 0644 LICENSE "$STAGE/usr/share/doc/electron/LICENSE"
install -m 0644 README.md "$STAGE/usr/share/doc/electron/README.md"

cat > "$STAGE/usr/lib/systemd/user/electron-updater.service" << 'EOF'
[Unit]
Description=electron Git release update listener
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/electron update --watch --apply --interval 3600
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
EOF

cat > "$STAGE/DEBIAN/control" << EOF
Package: electron
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Maintainer: Nama Research Lab <https://github.com/Nama-ResearchLab/electron>
Description: Pure Rust CPU inference engine with self-healing ABFT
 Runs Gemma-3, Qwen2/Qwen2.5, and BitNet b1.58 models offline on CPUs.
EOF

mkdir -p "$OUT_DIR"
dpkg-deb --build --root-owner-group "$STAGE" "$OUT_DIR/${PKG_NAME}.deb"
echo "Built $OUT_DIR/${PKG_NAME}.deb"
