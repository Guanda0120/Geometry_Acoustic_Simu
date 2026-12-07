# Budgeted E3 / E4 cloud run

Target: Alibaba Cloud Shanghai, c9i.8xlarge, 32 vCPU / 64 GiB,
Ubuntu x86_64, 40 GiB system disk, pay-as-you-go. Observed on 2026-11-06:
6.239 CNY/hour including the disk, plus outgoing traffic at 0.8 CNY/GB.
Recheck the final quote before purchase. This is 16 cores with two threads each.

For a roughly 20 CNY budget, schedule cloud-side instance release 165 minutes
after creation (about 17.16 CNY fixed charges). Reserve the remaining budget
for traffic and billing variation. Keep setup within this same paid window.
Do not treat a process timeout or OS shutdown as stopping billing.

1. Set and verify the provider-side release time before starting work.
2. Upload only the prepared source/input bundle to the user's own instance.
3. Install Python 3.11 and uv from official sources. In the repository, run
   `uv sync --frozen --no-dev --python 3.11`.
4. Set `DEADLINE_EPOCH` to at least ten minutes before instance release, then
   run `bash scripts/cloud/run_e3_e4.sh` in a detached session.
5. Download completed results and logs periodically, and again before release.
   The system disk will be deleted with the instance; do not rely on recovering
   files after release. If setup or computation is slow, preserve partial work
   and respect the deadline rather than extending the paid window.

The runner keeps the existing scientific defaults (all three rooms, five seeds,
100 rays/m3), runs E4 before E3, and saves each room separately. This produces
per-room CSV/figures instead of the usual combined figure. It does not promise
completion within the budget. It stops on errors or timeout, with status.tsv
and logs identifying incomplete work. No instance is created by these scripts.

# E6 cloud run (fault reinsertion)

Same instance type and the same steps 1-5 as above, with `bash scripts/cloud/run_e6.sh` in step 4. The
runner executes the known-answer checks for the baseline and the seven faults first, then the classroom and
the lecture hall (20 seeds, 100 rays/m3, baseline and seven mutants each); `CASES="classroom lecture_hall
mf_hall"` adds the hall. Each step writes its own folder under `output/cloud/<run>/fault_reinsertion/`
(`checks`, then one per room), so the matrix is spread over the `matrix.csv` files of the steps. Expected
well under one hour on 32 vCPU without the hall; schedule the instance release accordingly (90 minutes
leaves room for the setup).

# BRAS CR4 cloud run (external benchmark)

The bundle holds the repository and `data/bras_cr4/` (the two models made by `scripts/bras_obj_to_3dm.py` from
the dataset OBJ, the positions and the measured parameters). `run_cr4.sh` checks the inputs, then runs source
S1 and source S2 as two steps (841,440 rays each, image sources to order 2, 4.0 s traced, seed 1) into
`output/cloud/<run>/bras_cr4/`: `S1/` and `S2/` (result.npz, histograms.csv, parameters.csv, run_info.json),
and the combined `parameters.csv` and `comparison.csv`, rewritten after each source. Expected about 35 minutes
per source on 32 vCPU (a lecture-hall run took 2.2 s there against 4.6 s on a 10-core Apple M4, and CR4 took
75 minutes per source on the M4).

## Without waiting: upload to OSS

With `OSS_DEST` set, the run folder is copied to OSS at the start, after each source and at the end (also
after an error or the deadline), so nobody has to stay connected or download before the release.

Once, before the run:

1. A bucket in the region of the instance (e.g. cn-shanghai). The upload uses the internal endpoint
   `oss-<region>-internal.aliyuncs.com`, which has no traffic charges within the region.
2. An instance RAM role (trusted entity: ECS) with a policy that only allows writing under one prefix, and
   attach it to the instance (at creation, or later in the instance settings):

       {"Version": "1", "Statement": [{"Effect": "Allow", "Action": ["oss:PutObject"],
                                        "Resource": ["acs:oss:*:*:<bucket>/<prefix>/*"]}]}

   Without a role, run `aliyun configure` on the instance with the AccessKey of a RAM user that has the same
   policy, and leave `OSS_ROLE` unset.

On the instance (same instance type and release schedule as above; a 2-hour release window leaves room for
setup and the upload):

1. Install uv from its official source, upload the bundle and unpack it (`tar xzf cr4-upload.tar.gz`).
2. In `Geometry_Acoustic_Simu/`:

       OSS_DEST=oss://<bucket>/<prefix> OSS_ROLE=<role> DEADLINE_MINUTES=<minutes> SHUTDOWN_WHEN_DONE=1 \
           bash scripts/cloud/start_cr4.sh

   `DEADLINE_MINUTES` counts from now and must end at least 10 minutes before the release. The script installs
   the Alibaba Cloud CLI if needed, syncs the environment, writes a small test file to
   `oss://<bucket>/<prefix>/_preflight/` (so a wrong bucket, region or role fails now), starts `run_cr4.sh` in
   the background and prints where the results will appear. The session can then be closed.
3. Results: `oss://<bucket>/<prefix>/<run>/`; `status.tsv` there shows the progress and `COMPLETE.txt` the end.
   `SHUTDOWN_WHEN_DONE=1` powers the instance off after the last upload; whether that stops the compute
   charges depends on the stop mode of the instance, so the scheduled release remains the reliable stop.

Without `OSS_DEST`, `bash scripts/cloud/run_cr4.sh` with `DEADLINE_EPOCH` runs as the other runners do, and the
results must be downloaded before the release.

## Unattended start (ECS user data)

`userdata_cr4.sh` does the steps above without logging in: give it as the user data of a new Ubuntu 24.04
instance after filling in its `@...@` fields (bucket, prefix, role, region, bundle name, deadline in Unix
seconds). The bundle must be in `oss://<bucket>/<prefix>/bundles/`, so the role also needs `oss:GetObject` on
`acs:oss:*:*:<bucket>/<prefix>/bundles/*`. On first boot the script installs the CLI, fetches the bundle,
installs the versions locked in `uv.lock` from the Alibaba Cloud PyPI mirror, writes the test file to
`_preflight/` and starts `run_cr4.sh` as the systemd unit `gasim-cr4` (powers off when done). Its log goes to
`oss://<bucket>/<prefix>/_bootstrap/<instance>-started.log`, or `-failed.log` (and the instance powers off).
It doesn't use `uv sync`: that downloads from the files.pythonhosted.org addresses in `uv.lock`, which stalled
for 20 minutes on an instance in cn-shanghai. For a manual start in a mainland region, install the environment
the way step 3 of the script does before running `start_cr4.sh`.
