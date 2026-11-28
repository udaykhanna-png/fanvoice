#!/bin/bash
# Double-click this file to start FanVoice and open it in your browser.
# It runs entirely on this computer. Close this window (or press Ctrl+C) to stop it.
cd "$(dirname "$0")" || exit 1

if [ ! -x ".venv/bin/python" ]; then
  echo "FanVoice is not set up yet: the .venv folder is missing."
  echo "Set it up once with:  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  read -r -p "Press Return to close."
  exit 1
fi

exec .venv/bin/python -m backend.main --open
