#!/bin/bash
# Overnight Act 1 launcher (dataset v2): watchdog ollama serve, wait for
# memory, warm up, smoke test, then run the resumable Act 1 queue.
# Logs to eval/runner.log; heartbeat to eval/heartbeat.txt every poll.
# Memory threshold is NOT lowered: loading the 1.93GB model below
# MemAvailable 1600MB risks OOM-killing unrelated processes on this VM.
# Paths are configurable: REPO_DIR (default: the repository containing
# this script) and OLLAMA_BIN (default: `ollama` on PATH).
set -u
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OLLAMA_BIN="${OLLAMA_BIN:-$(command -v ollama || echo ollama)}"
cd "$REPO_DIR" || { echo "cannot cd to $REPO_DIR"; exit 1; }
LOG=eval/runner.log
HEARTBEAT=eval/heartbeat.txt
DATASET=data/dataset_v2.jsonl
exec >> "$LOG" 2>&1
echo "=== overnight launcher start $(TZ=Asia/Tokyo date '+%F %T JST') dataset=$DATASET ==="

ensure_ollama() {
  if curl -s -m 3 http://127.0.0.1:11434/api/tags > /dev/null; then
    OLLAMA_STATE=up
  else
    echo "$(TZ=Asia/Tokyo date '+%T') ollama serve down, restarting"
    OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
      nohup "$OLLAMA_BIN" serve >> eval/ollama.log 2>&1 &
    sleep 5
    if curl -s -m 3 http://127.0.0.1:11434/api/tags > /dev/null; then
      OLLAMA_STATE=restarted
    else
      OLLAMA_STATE=down
    fi
  fi
}

# wait until enough memory is available to load the model safely
while true; do
  ensure_ollama
  AVAIL=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  RAW=0
  [ -f eval/raw_act1.jsonl ] && RAW=$(wc -l < eval/raw_act1.jsonl)
  echo "$(TZ=Asia/Tokyo date '+%F %T JST') heartbeat MemAvailable=${AVAIL}MB ollama=$OLLAMA_STATE dataset=v2 raw_lines=$RAW" > "$HEARTBEAT"
  echo "$(TZ=Asia/Tokyo date '+%T') MemAvailable=${AVAIL}MB ollama=$OLLAMA_STATE raw=$RAW"
  if [ "$AVAIL" -ge 1600 ] && [ "$OLLAMA_STATE" != "down" ]; then
    break
  fi
  sleep 120
done

echo "memory OK, warming up model"
python3 - <<'PY'
import sys, time
sys.path.insert(0, "src")
from judge import ollama_generate
t0 = time.time()
text, lat = ollama_generate("「はい」とだけ答えてください。", num_predict=16)
print(f"warmup ok latency={lat:.1f}s response={text[:50]!r}")
PY
if [ $? -ne 0 ]; then
  echo "WARMUP FAILED, aborting launcher (raw queue untouched)"
  exit 1
fi

echo "smoke: first 12 jobs"
python3 src/run_act1.py --limit 12
echo "smoke done, starting full queue (resumable)"
python3 src/run_act1.py
echo "=== queue finished $(TZ=Asia/Tokyo date '+%F %T JST') ==="
python3 src/summarize.py
