#!/usr/bin/env bash
# One-time setup for the BCI hackathon kit.
#
# Creates a Python venv, installs backend + SDK + example deps, and
# installs the frontend dashboard's npm packages. Safe to re-run.

set -e
cd "$(dirname "$0")"

PY=${PYTHON:-python3}

# ---- Python venv -----------------------------------------------------------
if [ ! -d .venv ]; then
  echo "[setup] creating venv at .venv (using $PY)"
  "$PY" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# ---- Python deps -----------------------------------------------------------
echo "[setup] upgrading pip"
pip install --upgrade pip --quiet

echo "[setup] installing backend + SDK deps"
pip install -r requirements.txt

# Optional but used by the pygame examples (ssvep_snake, mi_cursor, mi_breakout).
echo "[setup] installing pygame (used by example apps)"
pip install pygame --quiet

# ---- Frontend deps ---------------------------------------------------------
if command -v npm >/dev/null 2>&1; then
  echo "[setup] installing frontend deps"
  (cd frontend && npm install --silent)
else
  echo "[setup] WARNING: npm not found — skipping frontend install."
  echo "        Install Node.js to use the dashboard."
fi

echo ""
echo "[setup] done."
echo "[setup] next: ./start.sh   (or ./start.sh --real for a real headset)"
