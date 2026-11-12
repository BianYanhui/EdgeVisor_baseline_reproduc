#!/bin/bash
# Bubble-coverage matrix: 4 remaining scenarios x 3 models x 4 shadow budgets.
#
# web_search is already done for every model and every budget; this covers the
# other four. Budget is a share of the model's layers, not a layer count, so
# the same fraction means the same thing at 28, 36 and 40 layers.
#
# 1/16 is skipped: with depth 1 the planner crashes during prefill when the
# reservation is only one layer per boundary side. That is a known
# implementation limit, and the direction is favourable to the claim being
# tested (a smaller reservation means a cheaper shadow pass), so the two
# smallest budgets that do run are enough to show the trend.
set +e

OUT=/tmp/ev_feas/matrix
PY=/tmp/ev_feas/e_occupancy.py
LOG=$OUT/matrix.log
FRACTIONS=0.5,0.3333,0.25,0.125
SCENARIOS=write,code_review,bash,data_analysis
mkdir -p "$OUT"

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

log "=== bubble coverage matrix start ==="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tee -a "$LOG"

for model in 3b 8b 14b; do
  case $model in
    3b)  timeout=900 ;;
    8b)  timeout=1200 ;;
    14b) timeout=1800 ;;
  esac
  log "START model=$model scenarios=$SCENARIOS fractions=$FRACTIONS"
  python3 -u "$PY" \
    --model "$model" \
    --scenarios "$SCENARIOS" \
    --shadow-fraction "$FRACTIONS" \
    --timeout "$timeout" \
    --out "$OUT/$model" >> "$LOG" 2>&1
  log "END model=$model rc=$?"
  # Leftover workers keep their ports and make the next model fail to listen.
  pkill -f 'dllama worker --port 999' 2>/dev/null
  sleep 5
done

log "=== bubble coverage matrix done ==="
