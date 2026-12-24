#!/usr/bin/env bash
# electron universal installer for macOS & Linux
# Usage:
#   curl -fsSL https://nama-researchlab.github.io/electron/install.sh | sh
#   curl -fsSL https://nama-researchlab.github.io/electron/install.sh | sh -s -- --watch
set -euo pipefail

REPO="${ELECTRON_REPO:-Nama-ResearchLab/electron}"
VERSION="${ELECTRON_VERSION:-latest}"
INSTALL_DIR="${ELECTRON_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE=0
ENABLE_WATCH=0

for arg in "$@"; do
  case "$arg" in
    --from-source) FROM_SOURCE=1 ;;
    --watch) ENABLE_WATCH=1 ;;
    --version=*) VERSION="${arg#--version=}" ;;
  esac
done

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
RAW_ARCH="$(uname -m)"
case "$RAW_ARCH" in
  x86_64|amd64) ARCH="x86_64" ;;
  arm64|aarch64) ARCH="aarch64" ;;
  *) ARCH="$RAW_ARCH" ;;
esac

mkdir -p "$INSTALL_DIR"

if [ "$VERSION" = "latest" ] && command -v curl >/dev/null 2>&1; then
  VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
  [ -n "$VERSION" ] || VERSION="v0.1.2"
fi

INSTALLED=0
if [ "$FROM_SOURCE" -eq 0 ] && command -v curl >/dev/null 2>&1; then
  URLS=()
  if [ "$OS" = "darwin" ]; then
    URLS+=(
      "https://github.com/${REPO}/releases/download/${VERSION}/electron-${VERSION}-macos-universal.tar.gz"
      "https://github.com/${REPO}/releases/download/${VERSION}/electron-${VERSION}-macos-${ARCH}.tar.gz"
    )
  else
    URLS+=(
      "https://github.com/${REPO}/releases/download/${VERSION}/electron-${VERSION}-linux-${ARCH}.tar.gz"
    )
  fi

  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT

  for u in "${URLS[@]}"; do
    if curl -fsSL "$u" -o "$TMP/pack.tar.gz" 2>/dev/null; then
      if tar -xzf "$TMP/pack.tar.gz" -C "$TMP" 2>/dev/null; then
        for bin in electron electron-serve electron-bench; do
          FOUND="$(find "$TMP" -maxdepth 3 -type f -name "$bin" | head -n 1 || true)"
          if [ -n "$FOUND" ]; then
            cp -f "$FOUND" "$INSTALL_DIR/$bin"
            chmod +x "$INSTALL_DIR/$bin"
            if [ "$OS" = "darwin" ] && command -v xattr >/dev/null 2>&1; then
              xattr -d com.apple.quarantine "$INSTALL_DIR/$bin" 2>/dev/null || true
            fi
          fi
        done
        echo "Installed prebuilt electron (${VERSION}) to ${INSTALL_DIR} from ${u}"
        INSTALLED=1
        break
      fi
    fi
  done
fi

if [ "$INSTALLED" -eq 0 ]; then
  if ! command -v cargo >/dev/null 2>&1; then
    echo "Prebuilt pack unavailable for ${OS}/${ARCH} and cargo was not found." >&2
    echo "Install Rust (https://rustup.rs) or download a release archive from https://github.com/${REPO}/releases" >&2
    exit 1
  fi
  echo "Building electron (${VERSION}) from source via cargo..."
  cargo install --git "https://github.com/${REPO}.git" --tag "$VERSION" --force --root "${HOME}/.local"
fi

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    for rc in "$HOME/.zshrc" "$HOME/.bashrc" "$HOME/.profile"; do
      if [ -f "$rc" ] && ! grep -q "$INSTALL_DIR" "$rc" 2>/dev/null; then
        printf '\nexport PATH="%s:$PATH"\n' "$INSTALL_DIR" >> "$rc"
      fi
    done
    echo "Added $INSTALL_DIR to shell PATH. Restart your shell or run: export PATH=\"$INSTALL_DIR:\$PATH\""
    ;;
esac

if [ "$ENABLE_WATCH" -eq 1 ]; then
  if [ "$OS" = "darwin" ]; then
    PLIST="$HOME/Library/LaunchAgents/com.namaresearchlab.electron.updater.plist"
    mkdir -p "$(dirname "$PLIST")" "$HOME/Library/Logs"
    cat > "$PLIST" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.namaresearchlab.electron.updater</string>
  <key>ProgramArguments</key>
  <array>
    <string>${INSTALL_DIR}/electron</string>
    <string>update</string>
    <string>--watch</string>
    <string>--apply</string>
    <string>--interval</string>
    <string>3600</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${HOME}/Library/Logs/electron-updater.log</string>
  <key>StandardErrorPath</key><string>${HOME}/Library/Logs/electron-updater.err.log</string>
</dict>
</plist>
EOF
    launchctl unload "$PLIST" 2>/dev/null || true
    launchctl load "$PLIST"
    echo "Registered macOS LaunchAgent update listener: $PLIST"
  elif command -v systemctl >/dev/null 2>&1; then
    UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$UNIT_DIR"
    cat > "$UNIT_DIR/electron-updater.service" << EOF
[Unit]
Description=electron Git release update listener
After=network-online.target

[Service]
Type=simple
ExecStart=${INSTALL_DIR}/electron update --watch --apply --interval 3600
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now electron-updater.service
    echo "Enabled systemd user update listener: electron-updater.service"
  fi
fi

echo "Done. Run: electron --help"
