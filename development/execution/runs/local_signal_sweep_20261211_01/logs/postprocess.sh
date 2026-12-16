#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../../.."
run=local_signal_sweep_20261211_01
folder=development/execution/runs/$run
while [ ! -f "$folder/replay_complete.json" ]; do
  if ! kill -0 724511 2>/dev/null; then
    echo 'Replay process exited before completion; inspect driver.log.'
    exit 1
  fi
  sleep 30
done
python -u development/report/analyze_report5.py --run-id "$run" --workers 24
python -u development/report/audit_report5.py --run-id "$run" --workers 24
python -u development/report/render_report5.py --run-id "$run"
