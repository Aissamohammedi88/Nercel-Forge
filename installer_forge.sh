#!/bin/sh
# Nercel Forge — installateur : cree l'icone sur le Bureau (Linux Mint)
# Usage :  bash installer_forge.sh [/chemin/vers/nercel-forge-1.0]
SRC="${1:-$(cd "$(dirname "$0")" && pwd)}"
SRC="$(cd "$SRC" && pwd)"
EXEC="$SRC/start_forge.sh"
ICON="$SRC/forge-icon.png"

[ -f "$SRC/forge_app.py" ] || { echo "Erreur : forge_app.py introuvable dans $SRC"; exit 1; }
[ -f "$ICON" ] || python3 - << EOF
import struct, zlib, os
path = "$ICON"
S, W, H, r = 16, 128, 128, 24
rows = []
for y in range(H):
    row = bytearray()
    for x in range(W):
        dx, dy = min(x, W-1-x), min(y, H-1-y)
        if dx < r and dy < r and (r-dx)**2 + (r-dy)**2 > r*r:
            row += bytes((0,0,0,0)); continue
        gx, gy = (x-8)//S, (y-8)//S
        grid = ["..####..", "..#.....", "..#.....", "..####..", "..#..#..", "..#..#..", "..####..", "........"]
        if 0 <= gx < 8 and 0 <= gy < 8 and grid[gy][gx] == "#":
            row += bytes((17,18,23,255))
        else:
            row += bytes((255,143,58,255))
    rows.append(bytes(row))
raw = b"".join(b"\x00" + r for r in rows)
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data) & 0xffffffff)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
open(path, "wb").write(png)
print("icone creee :", path)
EOF

mkdir -p "$HOME/.local/share/applications"
for d in "$HOME/Bureau" "$HOME/Desktop" "$HOME/.local/share/applications"; do
  [ -d "$d" ] || continue
  cat > "$d/nercel-forge.desktop" << EOF
[Desktop Entry]
Type=Application
Name=Nercel Forge
Comment=Usine agentique de Transformers - 308 options, app native
Exec=$EXEC
Icon=$ICON
Path=$SRC
Terminal=false
Categories=Development;Science;
EOF
  chmod +x "$d/nercel-forge.desktop"
  gio set "$d/nercel-forge.desktop" metadata::trusted true 2>/dev/null || true
  echo "icone creee : $d/nercel-forge.desktop"
done
echo "Termine. Double-clique sur Nercel Forge sur ton Bureau."
echo "(Si Mint demande : clic droit sur l'icone > Autoriser le lancement)"
