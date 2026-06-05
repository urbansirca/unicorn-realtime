#!/usr/bin/env bash
# Boot the full BCI stack in one terminal:
#   1. LSL source (simulator by default, --real for a Unicorn headset)
#   2. Backend  (server.py, FastAPI on :8000)
#   3. Dashboard (Vite on :5173)
#
# All three run in the background; logs are tailed to this terminal.
# Ctrl-C cleans up every child process.
#
# Usage:
#   ./start.sh             # simulator (no headset needed)
#   ./start.sh --real      # real Unicorn headset
#   ./start.sh --no-frontend  # skip the dashboard (headless mode)

set -e
cd "$(dirname "$0")"

USE_REAL=0
WITH_FRONTEND=1
for arg in "$@"; do
  case "$arg" in
    --real)        USE_REAL=1 ;;
    --no-frontend) WITH_FRONTEND=0 ;;
    -h|--help)
      cat <<'EOF'
Boot the BCI stack: LSL source + backend + dashboard.

Usage:
  ./start.sh                # simulator (no headset)
  ./start.sh --real         # real Unicorn headset
  ./start.sh --no-frontend  # skip the dashboard (headless mode)
  ./start.sh --help
EOF
      exit 0
      ;;
    *) echo "[start] unknown flag: $arg" ; exit 1 ;;
  esac
done

if [ "$USE_REAL" = "1" ]; then
  LSL_CMD="python unicorn2lsl.py"
  LSL_LABEL="Unicorn headset (unicorn2lsl.py)"
else
  LSL_CMD="python unicorn2lsl_sim.py"
  LSL_LABEL="simulator (unicorn2lsl_sim.py)"
fi

if [ ! -d .venv ]; then
  echo "[start] no venv found. Run ./setup.sh first."
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

LOG_DIR=$(mktemp -d -t bci-logs.XXXXXX)
echo "[start] logs → $LOG_DIR"

PIDS=()
cleanup() {
  echo ""
  echo "[start] shutting down..."
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  exit 0
}
trap cleanup INT TERM

echo "[start] LSL source: $LSL_LABEL"
$LSL_CMD > "$LOG_DIR/lsl.log" 2>&1 &
PIDS+=($!)

echo "[start] backend (server.py)"
python server.py > "$LOG_DIR/server.log" 2>&1 &
PIDS+=($!)

LOGS_TO_TAIL=("$LOG_DIR/lsl.log" "$LOG_DIR/server.log")

if [ "$WITH_FRONTEND" = "1" ]; then
  if [ -d frontend/node_modules ]; then
    echo "[start] frontend (npm run dev)"
    (cd frontend && npm run dev) > "$LOG_DIR/frontend.log" 2>&1 &
    PIDS+=($!)
    LOGS_TO_TAIL+=("$LOG_DIR/frontend.log")
  else
    echo "[start] WARNING: frontend/node_modules missing. Run ./setup.sh."
  fi
fi

echo ""
echo "=============================================="
echo " Dashboard:  http://localhost:5173"
echo " Backend:    http://localhost:8000"
echo " Logs:       $LOG_DIR"
echo " Ctrl-C to stop everything."
echo "=============================================="
echo ""

# Wait briefly so the first log lines from each child arrive before we tail.
sleep 1
tail -f "${LOGS_TO_TAIL[@]}"
