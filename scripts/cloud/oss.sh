# Upload helpers for the cloud runners: copy result folders to Alibaba Cloud OSS with the Alibaba Cloud CLI
# (aliyun oss cp), so results survive the release of the instance and nobody has to wait to download them.
# Source this file; it does nothing unless OSS_DEST is set.
#
#   OSS_DEST     oss://bucket/prefix, e.g. oss://my-bucket/gasim (no trailing slash needed)
#   OSS_REGION   region of the bucket, default cn-shanghai
#   OSS_ENDPOINT default oss-<region>-internal.aliyuncs.com: the internal endpoint, free of traffic charges
#                when the instance is in the same region as the bucket
#   OSS_ROLE     name of the instance RAM role (no keys on the instance). Without it the CLI uses its
#                configured profile (aliyun configure).

oss_enabled() {
    [[ -n "${OSS_DEST:-}" ]]
}

oss_cp() {
    # oss_cp <local file or directory> <oss:// destination>; extra arguments are passed to aliyun oss cp
    local source="$1" destination="$2"
    shift 2
    local region="${OSS_REGION:-cn-shanghai}"
    local auth=()
    if [[ -n "${OSS_ROLE:-}" ]]; then
        auth=(--mode EcsRamRole --ram-role-name "$OSS_ROLE")
    fi
    aliyun oss cp "$source" "$destination" -f --region "$region" \
        -e "${OSS_ENDPOINT:-oss-$region-internal.aliyuncs.com}" ${auth[@]+"${auth[@]}"} "$@"
}

oss_sync_dir() {
    # oss_sync_dir <local directory> <oss:// prefix/>: upload the whole folder again (a few MB), which needs
    # only oss:PutObject; never fails the caller, errors go to <directory>/upload.log
    local directory="$1" destination="$2"
    oss_enabled || return 0
    if ! oss_cp "$directory" "$destination" -r >> "$directory/upload.log" 2>&1; then
        printf '%s upload to %s failed, see upload.log\n' "$(date -u +%FT%TZ)" "$destination" >&2
    fi
    return 0
}
