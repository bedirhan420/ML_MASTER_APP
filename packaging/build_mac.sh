#!/usr/bin/env bash
# macOS için "ML Master.app" ve DMG üretir.
# Kullanım: ./packaging/build_mac.sh     (proje kökünden ya da herhangi bir yerden)
# Gereksinim: python.org'dan ya da Homebrew'den Python 3.10+ (Tk dahil).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
VERSION="$("$PYTHON" -c 'import ml_master; print(ml_master.__version__)')"
ARCH="$(uname -m)"   # arm64 (Apple Silicon) veya x86_64 (Intel)

"$PYTHON" -c "import tkinter" || { echo "Bu Python'da Tkinter yok. Homebrew: brew install python-tk"; exit 1; }

if [ ! -d .venv-build ]; then
  "$PYTHON" -m venv .venv-build
fi
source .venv-build/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller

rm -rf build dist
pyinstaller packaging/ml_master.spec --noconfirm

# DMG: sürükle-bırak kurulum için Applications kısayolu ile
STAGE="$(mktemp -d)"
cp -R "dist/ML Master.app" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
DMG="dist/ML-Master-${VERSION}-macOS-${ARCH}.dmg"
hdiutil create -volname "ML Master" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
rm -rf "$STAGE"

echo ""
echo "Hazır:"
echo "  dist/ML Master.app"
echo "  $DMG"
