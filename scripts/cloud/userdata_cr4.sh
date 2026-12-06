#!/bin/bash
# First-boot script (ECS user data) for an unattended CR4 run on Ubuntu 24.04, run once as root by cloud-init.
# The instance needs a RAM role that may read the bundle and write under the result prefix. The launcher fills
# in the @...@ fields. Steps: install the Alibaba Cloud CLI, fetch and unpack the bundle from OSS, install uv
# and the versions locked in uv.lock from the Alibaba Cloud PyPI mirror into a Python 3.12 environment,
# write a test file to OSS, then run scripts/cloud/run_cr4.sh as its own systemd unit, which uploads the
# results and powers off.
# If any step before the run fails, the log goes to <prefix>/_bootstrap/ and the instance powers off.
set -euo pipefail
BUCKET='@BUCKET@'
PREFIX='@PREFIX@'
ROLE='@ROLE@'
REGION='@REGION@'
BUNDLE_KEY='@BUNDLE_KEY@'
DEADLINE_EPOCH='@DEADLINE_EPOCH@'

LOG=/var/log/gasim-bootstrap.log
exec > >(tee -a "$LOG") 2>&1
export HOME=/root DEBIAN_FRONTEND=noninteractive
INSTANCE_ID="$(curl -fsS --max-time 5 http://100.100.100.200/latest/meta-data/instance-id || hostname)"
oss() {
    aliyun oss cp "$1" "$2" -f --region "$REGION" -e "oss-$REGION-internal.aliyuncs.com" \
        --mode EcsRamRole --ram-role-name "$ROLE"
}
upload_log() {
    if command -v aliyun > /dev/null; then
        oss "$LOG" "oss://$BUCKET/$PREFIX/_bootstrap/$INSTANCE_ID-$1.log" || true
    fi
}
handed_over=0
on_exit() {
    local code=$?
    if (( handed_over == 0 )); then
        echo "Bootstrap failed (exit $code); uploading the log and powering off"
        upload_log failed
        shutdown -h +1 || true
    fi
}
trap on_exit EXIT
echo "gasim CR4 bootstrap on $INSTANCE_ID at $(date -u +%FT%TZ), deadline $DEADLINE_EPOCH"

# 1. Alibaba Cloud CLI
tmp="$(mktemp -d)"
curl -fsSL --retry 3 https://aliyuncli.alicdn.com/aliyun-cli-linux-latest-amd64.tgz -o "$tmp/aliyun.tgz"
tar xzf "$tmp/aliyun.tgz" -C "$tmp"
install -m 755 "$tmp/aliyun" /usr/local/bin/aliyun
rm -rf "$tmp"
aliyun version

# 2. Bundle
mkdir -p /root/gasim
oss "oss://$BUCKET/$PREFIX/bundles/$BUNDLE_KEY" "/root/gasim/$BUNDLE_KEY"
tar xzf "/root/gasim/$BUNDLE_KEY" -C /root/gasim
cd /root/gasim/Geometry_Acoustic_Simu

# 3. uv and the locked package versions, both from the Alibaba Cloud PyPI mirror (internal address first).
# Not uv sync: it downloads from the files.pythonhosted.org URLs in uv.lock, which stalled for 20 min here.
apt-get update -q
apt-get install -y -q python3-venv
python3 -m venv /opt/uv
MIRROR=http://mirrors.cloud.aliyuncs.com/pypi/simple/
if ! /opt/uv/bin/pip install -q uv -i "$MIRROR" --trusted-host mirrors.cloud.aliyuncs.com; then
    MIRROR=https://mirrors.aliyun.com/pypi/simple/
    /opt/uv/bin/pip install -q uv -i "$MIRROR"
fi
export PATH="/opt/uv/bin:$PATH" UV_HTTP_TIMEOUT=120
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project -o /root/requirements.txt
uv pip install --python .venv/bin/python --index-url "$MIRROR" -r /root/requirements.txt
uv pip install --python .venv/bin/python --index-url "$MIRROR" --no-deps -e .
.venv/bin/python -c "import gasim, numba, rhino3dm"

# 4. Upload check, then the run as its own unit so it outlives cloud-init
source scripts/cloud/oss.sh
export OSS_DEST="oss://$BUCKET/$PREFIX" OSS_ROLE="$ROLE" OSS_REGION="$REGION"
mkdir -p output/cloud
echo "Upload check from $INSTANCE_ID at $(date -u +%FT%TZ)" > output/preflight.txt
oss_cp output/preflight.txt "$OSS_DEST/_preflight/$INSTANCE_ID.txt"
systemd-run --unit=gasim-cr4 --working-directory="$PWD" \
    --setenv=DEADLINE_EPOCH="$DEADLINE_EPOCH" --setenv=OSS_DEST="$OSS_DEST" --setenv=OSS_ROLE="$ROLE" \
    --setenv=OSS_REGION="$REGION" --setenv=SHUTDOWN_WHEN_DONE=1 --setenv=PATH="$PATH" --setenv=HOME=/root \
    bash scripts/cloud/run_cr4.sh
# The run has started once it has written its run folder (after its input checks)
for _ in $(seq 120); do
    if [[ -f output/cloud/latest-run.txt ]] || ! systemctl is-active --quiet gasim-cr4; then break; fi
    sleep 1
done
if [[ ! -f output/cloud/latest-run.txt ]]; then
    journalctl -u gasim-cr4 --no-pager | tail -40
    exit 1
fi
handed_over=1
echo "Run started as systemd unit gasim-cr4: $(cat output/cloud/latest-run.txt)"
upload_log started
