#!/bin/sh
# Nercel Forge — lance l'app desktop (aucun navigateur)
cd "$(dirname "$0")" || exit 1
if ! python3 -c "import numpy" >/dev/null 2>&1; then
  echo "numpy manquant. Fais :  pip install numpy   (ou sudo apt install python3-numpy)"
  exit 1
fi
if ! python3 -c "import tkinter" >/dev/null 2>&1; then
  echo "Tkinter manquant. Fais :  sudo apt install -y python3-tk"
  exit 1
fi
if pgrep -f "python3 forge_app.py" >/dev/null 2>&1; then
  echo "Nercel Forge est deja ouvert."
  exit 0
fi
nohup python3 forge_app.py >> forge.log 2>&1 &
echo "Nercel Forge lance — la fenetre native s'ouvre."
