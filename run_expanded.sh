#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${LOCK_FILE:?Set LOCK_FILE to the absolute path of the shared compute lock}"
PYTHON=${PYTHON:-python}
[[ $# == 1 ]] || { echo "Usage: LOCK_FILE=/path/to/lock ./run_expanded.sh OUTPUT" >&2; exit 2; }
output=$1
exec 9>"$LOCK_FILE"
flock -w 7200 9
if [[ -d $output ]] && [[ -n $(ls -A "$output") ]]; then
    echo "Refusing to overwrite $output" >&2
    exit 1
fi
cpus=$("$PYTHON" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:3])))')
name="qdrant-chunking-expanded-$$-$RANDOM"
id=$(docker run --pull never --rm -d --name "$name" --cpus=3 --cpuset-cpus="$cpus" --memory=4g \
    -e QDRANT__TELEMETRY_DISABLED=true -e QDRANT__SERVICE__MAX_WORKERS=3 \
    -e QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=3 \
    -e QDRANT__STORAGE__PERFORMANCE__MAX_OPTIMIZATION_THREADS=1 \
    -p 127.0.0.1::6333 qdrant/qdrant:v1.21.0)
trap 'docker stop "$id" >/dev/null' EXIT
port=$(docker port "$id" 6333/tcp | sed -n 's/^127.0.0.1://p')
export QDRANT_URL="http://127.0.0.1:$port"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ready=false
for _ in $(seq 1 60); do
    if curl -fsS "$QDRANT_URL/" >/dev/null 2>&1; then ready=true; break; fi
    sleep 1
done
if [[ $ready != true ]]; then echo "Dedicated Qdrant server did not start" >&2; exit 1; fi
taskset -c "$cpus" "$PYTHON" expanded.py --output "$output"
