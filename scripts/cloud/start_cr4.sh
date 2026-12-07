#!/usr/bin/env bash
# One-command start of the CR4 cloud run: set up the environment, check the upload to OSS while you are still
# connected, start scripts/cloud/run_cr4.sh in the background and return, so the session can be closed.
# Run from the repository root of the unpacked bundle, e.g.
#
#   OSS_DEST=oss://my-bucket/gasim OSS_ROLE=gasim-oss-writer DEADLINE_MINUTES=100 SHUTDOWN_WHEN_DONE=1 \
#       bash scripts/cloud/start_cr4.sh
#
# DEADLINE_MINUTES (from now) or DEADLINE_EPOCH: computation deadline, at least 10 min before the release
# time of the instance. OSS_DEST, OSS_REGION, OSS_ENDPOINT, OSS_ROLE: see scripts/cloud/oss.sh. Without
# OSS_DEST nothing is uploaded and the results are lost with the instance. SHUTDOWN_WHEN_DONE=1: power off
# after the last upload; the scheduled release of the instance still applies.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cloud/oss.sh
if [[ -z "${DEADLINE_EPOCH:-}" ]]; then
    : "${DEADLINE_MINUTES:?Set DEADLINE_MINUTES (from now) or DEADLINE_EPOCH, at least 10 min before the release}"
    DEADLINE_EPOCH=$(( $(date +%s) + DEADLINE_MINUTES * 60 ))
fi
export DEADLINE_EPOCH

# 1. Python environment
command -v uv > /dev/null || { echo "uv is missing: install it first (scripts/cloud/README.md)" >&2; exit 1; }
uv sync --frozen --no-dev --python "${PYTHON_VERSION:-3.11}"

# 2. Upload check, so a wrong bucket, region or role shows up now and not after the run
mkdir -p output/cloud
if oss_enabled; then
    if ! command -v aliyun > /dev/null; then
        echo "Installing the Alibaba Cloud CLI from aliyuncli.alicdn.com"
        tmp="$(mktemp -d)"
        curl -fsSL https://aliyuncli.alicdn.com/aliyun-cli-linux-latest-amd64.tgz -o "$tmp/aliyun.tgz"
        tar xzf "$tmp/aliyun.tgz" -C "$tmp"
        install -m 755 "$tmp/aliyun" /usr/local/bin/aliyun
        rm -rf "$tmp"
    fi
    probe="output/cloud/preflight-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).txt"
    printf 'Upload check from %s at %s\n' "$(hostname)" "$(date -u +%FT%TZ)" > "$probe"
    if ! oss_cp "$probe" "${OSS_DEST%/}/_preflight/$(basename "$probe")"; then
        echo "Upload to $OSS_DEST failed: fix the bucket, region or role before starting" >&2
        exit 1
    fi
    echo "Upload check passed: ${OSS_DEST%/}/_preflight/$(basename "$probe")"
else
    echo "OSS_DEST is not set: the results stay on this instance and are lost at its release"
fi

# 3. Start detached from this session and check that the run got past its input checks
rm -f output/cloud/latest-run.txt
launcher=(nohup)
if command -v setsid > /dev/null; then launcher=(setsid nohup); fi
"${launcher[@]}" bash scripts/cloud/run_cr4.sh > output/cloud/run_cr4.out 2>&1 < /dev/null &
pid=$!
for _ in $(seq 60); do
    if [[ -f output/cloud/latest-run.txt ]] || ! kill -0 "$pid" 2> /dev/null; then break; fi
    sleep 1
done
if [[ ! -f output/cloud/latest-run.txt ]]; then
    echo "run_cr4.sh did not start:" >&2
    tail -20 output/cloud/run_cr4.out >&2
    exit 1
fi
run_dir="$(cat output/cloud/latest-run.txt)"
echo "Running (pid $pid); computation stops at the latest in $(( (DEADLINE_EPOCH - $(date +%s)) / 60 )) min"
echo "Run folder on this instance: $run_dir"
if oss_enabled; then echo "Results: ${OSS_DEST%/}/$(basename "$run_dir")/ (uploaded after each source)"; fi
echo "You can close this session now."
