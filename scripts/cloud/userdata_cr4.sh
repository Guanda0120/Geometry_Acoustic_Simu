#!/bin/bash
# First-boot script (ECS user data) for an unattended CR4 run on Ubuntu 24.04, run once as root by cloud-init.
# The instance needs a RAM role that may read the bundle and write under the result prefix. The launcher fills
# in the @...@ fields. Steps: install the Alibaba Cloud CLI, fetch and unpack the bundle from OSS, install uv
# and the versions locked in uv.lock from the Alibaba Cloud PyPI mirror into a Python 3.12 environment,
# write a test file to OSS, then run scripts/cloud/run_cr4.sh for the sources in @SOURCES@ as its own systemd
# unit, which uploads the results; a watcher unit uploads a health log every 2 minutes and powers off after a
# successful final upload.
# If any step before the run fails, the log goes to <prefix>/_bootstrap/ and the instance powers off.
set -euo pipefail
BUCKET='@BUCKET@'
PREFIX='@PREFIX@'
ROLE='@ROLE@'
REGION='@REGION@'
BUNDLE_KEY='@BUNDLE_KEY@'
DEADLINE_EPOCH='@DEADLINE_EPOCH@'
SOURCES='@SOURCES@'  # e.g. S1 S2, or S2 alone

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

# 0. No automatic upgrades or service restarts while the run is on: after an unattended upgrade, needrestart
# restarted the run's systemd unit (CR4 S2 on 2026-12-07 lost 32 minutes; on 2026-12-06 the restart most likely
# fired the run's exit trap, which powered the instance off before the upload).
mkdir -p /etc/needrestart/conf.d
printf '%s\n' '$nrconf{restart} = "l";' '$nrconf{override_rc}{qr(^gasim)} = 0;' \
    > /etc/needrestart/conf.d/90-gasim.conf
systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service || true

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

# 4. Upload check, then the run as its own unit so it outlives cloud-init. The run itself does not power off
# (SHUTDOWN_WHEN_DONE=0); the watcher of step 5 does, and only after a successful final upload.
source scripts/cloud/oss.sh
export OSS_DEST="oss://$BUCKET/$PREFIX" OSS_ROLE="$ROLE" OSS_REGION="$REGION"
mkdir -p output/cloud
echo "Upload check from $INSTANCE_ID at $(date -u +%FT%TZ)" > output/preflight.txt
oss_cp output/preflight.txt "$OSS_DEST/_preflight/$INSTANCE_ID.txt"
systemd-run --unit=gasim-cr4 --working-directory="$PWD" \
    --setenv=DEADLINE_EPOCH="$DEADLINE_EPOCH" --setenv=OSS_DEST="$OSS_DEST" --setenv=OSS_ROLE="$ROLE" \
    --setenv=OSS_REGION="$REGION" --setenv=SOURCES="$SOURCES" --setenv=SHUTDOWN_WHEN_DONE=0 \
    --setenv=PATH="$PATH" --setenv=HOME=/root bash scripts/cloud/run_cr4.sh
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
# 5. Watcher: every 2 minutes append memory, disk, load, the run's last log lines and kernel messages to
# /var/log/gasim-health.log and upload it to <prefix>/_bootstrap/<instance>-health.log. When the run has ended,
# add its journal and the health log to the run folder and upload the folder again; power off only if that
# worked, otherwise stay on (for Cloud Assistant) until the scheduled release.
cat > /root/gasim-watch.sh <<'WATCH'
#!/bin/bash
set -u
cd /root/gasim/Geometry_Acoustic_Simu
source scripts/cloud/oss.sh
run_dir="$(cat output/cloud/latest-run.txt)"
health=/var/log/gasim-health.log
remote="${OSS_DEST%/}/_bootstrap/$INSTANCE_ID-health.log"
while true; do
    {
        echo "=== $(date -u +%FT%TZ)  run unit: $(systemctl is-active gasim-cr4)"
        uptime
        free -m
        df -h / | tail -1
        ps -eo pid,rss,pcpu,etime,args --sort=-rss | head -4 | cut -c1-160
        tail -n 2 "$run_dir"/bras_cr4/run_*.log 2> /dev/null
        dmesg -T 2> /dev/null | grep -i -E "oom|killed process|out of memory|panic|segfault|hung" | tail -3
    } >> "$health" 2>&1
    oss_cp "$health" "$remote" > /dev/null 2>&1 || true
    if ! systemctl is-active --quiet gasim-cr4; then break; fi
    sleep 120
done
journalctl -u gasim-cr4 --no-pager > "$run_dir/journal.txt" 2>&1
cp "$health" "$run_dir/health.log"
if oss_cp "$run_dir" "${OSS_DEST%/}/$(basename "$run_dir")/" -r >> "$health" 2>&1; then
    echo "$(date -u +%FT%TZ) final upload ok" >> "$health"
    oss_cp "$health" "$remote" > /dev/null 2>&1 || true
    if [[ "${SHUTDOWN_WHEN_DONE:-0}" == 1 ]]; then shutdown -h +1; fi
else
    echo "$(date -u +%FT%TZ) final upload failed: staying on until the release" >> "$health"
    oss_cp "$health" "$remote" > /dev/null 2>&1 || true
fi
WATCH
systemd-run --unit=gasim-watch --setenv=OSS_DEST="$OSS_DEST" --setenv=OSS_ROLE="$ROLE" \
    --setenv=OSS_REGION="$REGION" --setenv=INSTANCE_ID="$INSTANCE_ID" --setenv=SHUTDOWN_WHEN_DONE=1 \
    --setenv=PATH="$PATH" --setenv=HOME=/root bash /root/gasim-watch.sh
upload_log started
