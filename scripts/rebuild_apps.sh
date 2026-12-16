#!/bin/bash
# Rebuild and reinstall the app bundles on a Mac that already has Marvin
# installed: "Marvin Churri.app", MarvinBar and the force-quit switch.
#
# Run it after pulling a change to the build scripts or the companion, and
# once on every Mac to move from the old name (the app was called WhisperFlow
# until 2026-12). It removes the old-named bundles and their login item, so
# two engines never start side by side. The runtime folder, the log folder
# and the bundle ids keep the old name on purpose; nothing there moves.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="$HOME/Library/WhisperFlow"
APPDIR="$HOME/Applications"
NAME="Marvin Churri"

[[ -d "$DST" ]] || { echo "error: $DST not found — run install.command first" >&2; exit 1; }

bash "$SRC/scripts/sync_runtime.sh" >/dev/null
rsync -a --exclude __pycache__ "$SRC/scripts/" "$DST/scripts/"
rsync -a "$SRC/companion/" "$DST/companion/"

echo "building $NAME.app"
bash "$DST/scripts/build_app.sh" >/dev/null

echo "stopping the running engine and menu-bar companion"
pkill -x MarvinBar 2>/dev/null || true
pkill -f -- "-m app --menubar" 2>/dev/null || true
sleep 2

mkdir -p "$APPDIR"
rm -rf "$APPDIR/$NAME.app"
cp -R "$DST/$NAME.app" "$APPDIR/$NAME.app"
rm -rf "$APPDIR/WhisperFlow.app" "$APPDIR/Force Quit WhisperFlow.app" \
       "$DST/WhisperFlow.app"

if command -v swiftc >/dev/null 2>&1; then
    bash "$DST/scripts/build_marvinbar.sh" >/dev/null \
        || echo "warning: MarvinBar build failed (no menu-bar icon)"
else
    echo "warning: swiftc not found — MarvinBar not rebuilt"
fi
bash "$DST/scripts/build_kill_switch.sh" >/dev/null

osascript -e 'tell application "System Events" to delete (every login item whose name is "WhisperFlow")' >/dev/null 2>&1 || true
osascript -e "tell application \"System Events\" to if not (exists login item \"$NAME\") then make login item at end with properties {path:\"$APPDIR/$NAME.app\", hidden:false}" >/dev/null 2>&1 \
    || echo "warning: could not add the login item (System Settings → General → Login Items)"

open "$APPDIR/$NAME.app"
echo "installed and started: $APPDIR/$NAME.app"
