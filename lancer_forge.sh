cat << 'EOF' > ~/lancer_forge.sh
#!/usr/bin/env bash
set -e

BOLD='\033[1m'
CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${CYAN}${BOLD}=== [NERCEL FORGE 1.0 - COMPILATEUR & LANCEUR BUREAU] ===${NC}\n"

# 1. Recherche de l'archive
ARCHIVE=""
for cand in \
  "$HOME/nercel-forge-1.0.zip" \
  "$HOME/Téléchargements/nercel-forge-1.0.zip" \
  "$HOME/Downloads/nercel-forge-1.0.zip" \
  "$HOME/nercel-forge-1.0.tar.gz" \
  "$HOME/Téléchargements/nercel-forge-1.0.tar.gz" \
  "$HOME/Downloads/nercel-forge-1.0.tar.gz" \
  ./nercel-forge-1.0.zip \
  ./nercel-forge-1.0.tar.gz; do
    if [ -f "$cand" ]; then
        ARCHIVE="$cand"
        break
    fi
done

DEST="$HOME/nercel-forge-1.0"

if [ -n "$ARCHIVE" ]; then
    echo -e "${GREEN}📦 Archive détectée :${NC} $ARCHIVE"
    mkdir -p "$DEST"
    if [[ "$ARCHIVE" == *.zip ]]; then
        unzip -q -o "$ARCHIVE" -d "$DEST"
    else
        tar -xzf "$ARCHIVE" -C "$DEST"
    fi
    echo " Extraction terminée."
else
    echo -e "${YELLOW}ℹ️ Aucune nouvelle archive trouvée, vérification du dossier existant...${NC}"
fi

# 2. Localiser la racine exacte des sources (résolution de sous-dossier imbriqué)
FORGE_DIR="$DEST"
if [ ! -f "$FORGE_DIR/forge.py" ] && [ ! -f "$FORGE_DIR/forge_app.py" ] && [ ! -f "$FORGE_DIR/start_forge.sh" ]; then
    FOUND=$(find "$DEST" -maxdepth 3 -type f \( -name "forge.py" -o -name "start_forge.sh" \) -printf '%h\n' | head -n 1)
    if [ -n "$FOUND" ]; then
        FORGE_DIR="$FOUND"
    fi
fi

if [ ! -d "$FORGE_DIR" ]; then
    echo -e "${RED}❌ Dossier NERCEL FORGE introuvable.${NC}"
    echo "Déposez nercel-forge-1.0.zip dans votre dossier personnel ($HOME) ou Téléchargements."
    exit 1
fi

cd "$FORGE_DIR"
echo -e "${GREEN}📂 Répertoire de travail :${NC} $FORGE_DIR"

# 3. Normalisation des permissions et des retours à la ligne (CRLF -> LF)
chmod +x *.sh 2>/dev/null || true
sed -i 's/\r$//' *.sh 2>/dev/null || true

# 4. Compilation des modules Python
echo -e "\n${CYAN}⚙️ Compilation bytecode Python...${NC}"
COMPILE_OK=true
for pyfile in forge.py forge_app.py; do
    if [ -f "$pyfile" ]; then
        if python3 -m py_compile "$pyfile"; then
            echo -e "  [OK] $pyfile compilé sans erreur"
        else
            echo -e "  ${RED}[ERREUR] Échec de compilation sur $pyfile${NC}"
            COMPILE_OK=false
        fi
    fi
done

if [ "$COMPILE_OK" = false ]; then
    echo -e "${RED}Arrêt : Corrigez les erreurs de syntaxe ci-dessus.${NC}"
    exit 1
fi

# 5. Dépendances Node.js si package.json est présent
if [ -f "package.json" ] && [ ! -d "node_modules" ]; then
    echo -e "\n${CYAN}📦 Installation des dépendances Node.js...${NC}"
    npm install --silent 2>/dev/null || true
fi

# 6. Exécution de l'installateur natif si présent
if [ -f "installer_forge.sh" ]; then
    echo -e "\n${CYAN}🔧 Exécution de installer_forge.sh...${NC}"
    bash installer_forge.sh || true
fi

# 7. Démarrage du moteur FORGE
echo -e "\n${CYAN}🚀 Démarrage du moteur FORGE...${NC}"
# Tuer un ancien processus sur les ports usuels (3923, 5067, 8765)
fuser -k 3923/tcp 5067/tcp 8765/tcp 2>/dev/null || true

PID_ENGINE=""
if [ -f "start_forge.sh" ]; then
    bash start_forge.sh > /tmp/forge_engine.log 2>&1 &
    PID_ENGINE=$!
elif [ -f "forge_app.py" ]; then
    python3 forge_app.py > /tmp/forge_engine.log 2>&1 &
    PID_ENGINE=$!
elif [ -f "forge.py" ]; then
    python3 forge.py > /tmp/forge_engine.log 2>&1 &
    PID_ENGINE=$!
fi

# Attente active de l'écoute du serveur
echo -n "Vérification du service"
PORT_ACTIF=""
for i in {1..20}; do
    for p in 3923 5067 8765 8080 3000; do
        if nc -z 127.0.0.1 "$p" 2>/dev/null; then
            PORT_ACTIF="$p"
            break 2
        fi
    done
    echo -n "."
    sleep 0.5
done
echo ""

if [ -z "$PORT_ACTIF" ]; then
    echo -e "${YELLOW}⚠️ Aucun port standard détecté en écoute.${NC}"
    echo "Dernières lignes du journal (/tmp/forge_engine.log) :"
    tail -n 15 /tmp/forge_engine.log 2>/dev/null || true
    URL="http://127.0.0.1:3923"
else
    URL="http://127.0.0.1:$PORT_ACTIF"
    echo -e "${GREEN}✅ Service en ligne sur :${NC} $URL"
fi

# 8. Création du raccourci Bureau Linux Mint avec l'icône forge-icon.png
BUREAU="$HOME/Bureau"
[ ! -d "$BUREAU" ] && BUREAU="$HOME/Desktop"
ICON_PATH="$FORGE_DIR/forge-icon.png"

cat << DESKTOP_EOF > "$BUREAU/nercel-forge.desktop"
[Desktop Entry]
Version=1.0
Type=Application
Name=NERCEL Forge
Comment=Environnement de développement et déploiement Forge
Exec=$HOME/lancer_forge.sh
Icon=$ICON_PATH
Terminal=false
Categories=Development;IDE;
StartupNotify=true
DESKTOP_EOF
chmod +x "$BUREAU/nercel-forge.desktop"
gio set "$BUREAU/nercel-forge.desktop" metadata::trusted true 2>/dev/null || true

# 9. Lancement de la fenêtre de bureau autonome
echo -e "\n${GREEN}${BOLD}🖥️ Lancement de la fenêtre d'application NERCEL Forge...${NC}"

if command -v electron >/dev/null 2>&1; then
    electron --app="$URL" --window-size=1360,880 --user-data-dir="/tmp/forge-profile" >/dev/null 2>&1 &
elif command -v google-chrome >/dev/null 2>&1; then
    google-chrome --app="$URL" --window-size=1360,880 --user-data-dir="/tmp/forge-profile" >/dev/null 2>&1 &
elif command -v chromium >/dev/null 2>&1; then
    chromium --app="$URL" --window-size=1360,880 --user-data-dir="/tmp/forge-profile" >/dev/null 2>&1 &
elif command -v brave-browser >/dev/null 2>&1; then
    brave-browser --app="$URL" --window-size=1360,880 --user-data-dir="/tmp/forge-profile" >/dev/null 2>&1 &
else
    # Repli sans barre de navigation
    firefox --new-window "$URL" >/dev/null 2>&1 &
fi

echo -e "\n${GREEN}🎉 NERCEL FORGE 1.0 est compilé et lancé !${NC}"
echo "📁 Raccourci disponible sur votre Bureau."
EOF

chmod +x ~/lancer_forge.sh
~/lancer_forge.sh
