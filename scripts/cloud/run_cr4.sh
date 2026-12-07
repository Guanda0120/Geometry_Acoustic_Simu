#!/usr/bin/env bash
# BRAS CR4 external benchmark (experiments/bras_cr4.py). Run from the repository root on Linux after
# uv sync --frozen --no-dev, or let scripts/cloud/start_cr4.sh do the setup and start this in the background.
# DEADLINE_EPOCH must precede the cloud instance release time by at least 10 min.
# This stops computation; only the cloud release schedule stops instance billing.
# SOURCES selects the source positions (default: S1 S2); each is a separate step, so a finished source is
# kept if the next one reaches the deadline.
# With OSS_DEST set (see scripts/cloud/oss.sh) the run folder is uploaded at the start, after every source and
# at the end, also after an error or the deadline. SHUTDOWN_WHEN_DONE=1 powers the instance off after the
# last upload. RAYS_PER_M3 (default 100) is for tests only.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cloud/oss.sh
: "${DEADLINE_EPOCH:?Set an absolute computation deadline in Unix seconds}"
SOURCES="${SOURCES:-S1 S2}"
RAYS_PER_M3="${RAYS_PER_M3:-100}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-$(nproc)}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
PYTHON=.venv/bin/python
SOURCES="$SOURCES" "$PYTHON" - <<'PY'
import os
from pathlib import Path
from gasim.config import load_config
for source in os.environ['SOURCES'].split():
    config = load_config(f'configs/bras_cr4_{source.lower()}.toml')
    if not config.model.is_file():
        raise SystemExit(f'Missing required input: {config.model}')
for path in ('../data/bras_cr4/CR4_package/S_and_R_CR4.txt', '../data/bras_cr4/CR4_package/measured/measured_cr4.csv'):
    if not Path(path).is_file():
        raise SystemExit(f'Missing required input: {path}')
import numba, rhino3dm
print('Input and import checks passed; Numba threads:', numba.get_num_threads())
PY
run_name="$(date -u +%Y%m%dT%H%M%SZ)-$$"
run_dir="output/cloud/$run_name"
mkdir -p "$run_dir/bras_cr4"
printf '%s\n' "$run_dir" > output/cloud/latest-run.txt
printf 'experiment\tsource\texit_code\tfinished_utc\n' > "$run_dir/status.tsv"
if [[ -f ../source_manifest.json ]]; then cp ../source_manifest.json "$run_dir/"; fi
oss_destination="${OSS_DEST%/}/$run_name/"

finish() {
    local code=$?
    printf 'run\tall\t%s\t%s\n' "$code" "$(date -u +%FT%TZ)" >> "$run_dir/status.tsv"
    oss_sync_dir "$run_dir" "$oss_destination"
    if [[ "${SHUTDOWN_WHEN_DONE:-0}" == 1 ]]; then
        echo "Powering off in one minute (SHUTDOWN_WHEN_DONE=1)"
        shutdown -h +1 || echo "shutdown failed; the instance keeps running until its release time" >&2
    fi
}
trap finish EXIT
oss_sync_dir "$run_dir" "$oss_destination"

# Scientific defaults: 100 rays/m3 (841,440 rays), image sources to order 2, 4.0 s traced, seed 1.
for source in $SOURCES; do
    remaining=$((DEADLINE_EPOCH - $(date +%s)))
    if (( remaining <= 0 )); then exit 124; fi
    result=0
    timeout --signal=TERM --kill-after=15s "${remaining}s" \
        "$PYTHON" experiments/bras_cr4.py --sources "$source" --rays-per-m3 "$RAYS_PER_M3" --ism-order 2 \
        --max-time 4.0 --seed 1 --data ../data --output "$run_dir/bras_cr4" \
        > "$run_dir/bras_cr4/run_$source.log" 2>&1 || result=$?
    printf 'bras_cr4\t%s\t%s\t%s\n' "$source" "$result" "$(date -u +%FT%TZ)" >> "$run_dir/status.tsv"
    if (( result != 0 )); then exit "$result"; fi
    oss_sync_dir "$run_dir" "$oss_destination"
done
printf 'CR4 completed: %s.\n' "$SOURCES" | tee "$run_dir/COMPLETE.txt"
