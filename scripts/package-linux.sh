#!/usr/bin/env bash
# Packages a portable redistributable Linux x86_64 bundle (.tar.gz + AppDir / optional .AppImage)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="2.0.0"
PKG_NAME="BlackwellCosmos-v${VERSION}-Linux-x86_64"
APPDIR="dist/BlackwellCosmos.AppDir"
TAR_OUT="dist/${PKG_NAME}.tar.gz"

rm -rf "$APPDIR" "$TAR_OUT"
mkdir -p "${APPDIR}/usr/bin" "dist"

echo "==> Compiling optimized Linux x86_64 binary..."
g++ -std=c++20 -O3 -Wall -Wextra -Iinclude -pthread \
  src/main.cpp -o "${APPDIR}/usr/bin/blackwell-cosmos" \
  -lX11 -ldl -lm -pthread
strip "${APPDIR}/usr/bin/blackwell-cosmos"

cat > "${APPDIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${HERE}/usr/bin/blackwell-cosmos" "$@"
EOF
chmod +x "${APPDIR}/AppRun"

cat > "${APPDIR}/blackwell-cosmos.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Blackwell Cosmos v2.0
Comment=1M-Particle Self-Gravitating SPH & Kerr Black Hole Geodesic GPU Studio
Exec=blackwell-cosmos
Icon=blackwell-cosmos
Categories=Science;Astronomy;Graphics;
Terminal=false
EOF

cat > "${APPDIR}/blackwell-cosmos.svg" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <rect width="128" height="128" rx="26" fill="#090d1e"/>
  <ellipse cx="64" cy="64" rx="52" ry="20" transform="rotate(-18 64 64)" fill="none" stroke="#ffb338" stroke-width="6"/>
  <circle cx="64" cy="64" r="22" fill="#000" stroke="#ffd88a" stroke-width="3"/>
</svg>
EOF

cp README.md "${APPDIR}/README.md"

echo "==> Creating redistributable portable archive: ${TAR_OUT}..."
tar -C dist -czf "$TAR_OUT" BlackwellCosmos.AppDir

if command -v appimagetool >/dev/null 2>&1; then
  ARCH=x86_64 appimagetool "$APPDIR" "dist/${PKG_NAME}.AppImage"
  echo "==> Built AppImage: dist/${PKG_NAME}.AppImage"
fi

ls -lh "$TAR_OUT"
echo "==> Done! Recipients can extract and run: ./BlackwellCosmos.AppDir/AppRun"

