#!/usr/bin/env bash
# Builds a standalone native Apple Silicon (M1 / M2 / M3 / M4 / M5 arm64) macOS .app bundle
# and redistributable .dmg installer using ONLY built-in Apple Xcode Command Line Tools!
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

APP_NAME="BlackwellCosmos"
VERSION="2.0.0"
APP_BUNDLE="dist/${APP_NAME}.app"
DMG_STAGE="dist/dmg-stage"
DMG_OUT="dist/${APP_NAME}-v${VERSION}-macOS-AppleSilicon-arm64.dmg"

rm -rf "$APP_BUNDLE" "$DMG_STAGE" "$DMG_OUT"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources" "$DMG_STAGE"

echo "==> Compiling native Apple Metal 3 arm64 binary for Apple Silicon (M1-M5)..."
clang++ -std=c++20 -O3 -fobjc-arc -arch arm64 \
  -Wall -Wextra -Iinclude \
  src/main_macos_metal.mm \
  -framework Cocoa -framework Metal -framework QuartzCore -framework AudioToolbox \
  -o "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"

cat > "${APP_BUNDLE}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIdentifier</key>
  <string>app.harmonices.blackwell-cosmos</string>
  <key>CFBundleName</key>
  <string>Blackwell Cosmos</string>
  <key>CFBundleDisplayName</key>
  <string>Blackwell Cosmos v2.0</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

echo "==> Applying ad-hoc macOS code signature..."
codesign --force --deep --sign - "$APP_BUNDLE"

cp -R "$APP_BUNDLE" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"

echo "==> Packaging compressed macOS Disk Image: ${DMG_OUT}..."
hdiutil create -volname "Blackwell Cosmos v${VERSION}" \
  -srcfolder "$DMG_STAGE" \
  -ov -format UDZO \
  "$DMG_OUT"

rm -rf "$DMG_STAGE"
echo "================================================================================"
echo "  Built Apple Silicon (M1-M5) Redistributable DMG: ${DMG_OUT}"
echo "  First-launch note for recipients without Apple Notarization:"
echo "    Right-click 'BlackwellCosmos.app' -> Open (or run: xattr -cr /Applications/BlackwellCosmos.app)"
echo "================================================================================"

