---
venue: IROS
year: 2021
repo: ronuchit__LOFT_IROS_2021
url: https://github.com/ronuchit/LOFT_IROS_2021
commit: 1b365e4
paper: Learning Symbolic Operators for Task and Motion Planning
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: bundled (data/cover.p, blocks.p, painting.p)
demo: learns symbolic operators from the bundled demos with LOFT and plans on the test problems of the cover, blocks and painting environments
run_command: docker build -t osrr/ronuchit__loft_iros_2021:demo . && docker run --rm osrr/ronuchit__loft_iros_2021:demo
result: success
result_detail: "seed 1: cover 30/30, blocks 10/10, painting 30/30 solved; seeds 1-5: all 15 runs 100% (README: 100% on all seeds); cover data regeneration also works"
fixes: pinned 2021-era deps (numpy 1.19.5, pybullet 3.2.5 wheel, gym 0.18.0, pillow 7.2.0, pddlgym 0.0.4); pinned wheel 0.37.1 so gym 0.18 sdist builds; pinned pyperplan to Jan 2021 commit instead of @main; NDR cloned at pinned commit onto PYTHONPATH; bookworm base (bullseye-security packages 404)
image_size: 893 MB
build_minutes: 1
work_minutes: 25
date: "2026-12-12"
---

## Summary

LOFT learns lifted symbolic operators (NDRs, via a bottom-up ILP search) from 20 demonstrations plus random
transitions and uses them for task and motion planning (pyperplan heuristics + continuous-parameter sampling
with backtracking). Purely symbolic/CPU, no neural networks. A Docker image with the 2021 dependency stack
was built and the paper's code was run on all three environments with the bundled data: every test problem
was solved for seeds 1-5, matching the README's "100% test success rate on all seeds".

## Repository

- Python only (16 files), no Dockerfile, no ROS. Entry point `main.py` / `run.sh`.
- Dependencies: `numpy`, `pddlgym==0.0.4`, `pyperplan@main` (git), `pybullet`, plus the external NDR package
  (https://github.com/tomsilver/ndr, not pip-installable, must be on the path as `ndr`).
- Bundled data `data/{cover,blocks,painting}.p`; PyBullet assets in `envs/assets`.

## Steps

1. Read README, `run.sh`, `main.py`, `settings.py`, imports. NDR only needs `pddlgym` from `ndr.ndrs`.
2. First `Dockerfile` on `python:3.8-slim-bullseye`: `apt-get install git` failed with
   `404 Not Found ... debian-security/pool/updates/main/p/perl/...` -> switched to `python:3.8-slim-bookworm`.
3. pyperplan pinned to the last commit before the paper (`ec559e8`, 2021-01-29) instead of `@main`.
4. `pip install` failed: `pybullet==3.1.7` has no cp38 wheel (`unable to execute 'gcc'`) -> `pybullet==3.2.5`
   (oldest with a cp38 manylinux wheel); `gym==0.18.0` (pddlgym dependency) failed with
   `InvalidRequirement: ... opencv-python>=3.` from the modern `wheel` -> install `setuptools==57.5.0`,
   `wheel==0.37.1` first.
5. Resolver conflict `gym 0.18.0 depends on Pillow<=7.2.0` -> `pillow==7.2.0`. Build then succeeded (~50 s).
6. Added `docker/run_demo.sh` (default CMD, non-root user `loft`): runs `main.py` for each env/seed, parses
   `In total, solved N / M`, prints `[demo] RESULT: PASS|FAIL`; logs in a `mktemp -d` dir or `DEMO_LOG_DIR`.
7. Ran default demo (seed 1, ~18 s), then `DEMO_SEEDS=5` (~80 s), and the data-collection path for cover
   (`--collect_data 1`, then planning on the regenerated data: 30/30).

## Result

```
[demo] cover seed 1: In total, solved 30 / 30 (training 0.04319 s) -> ok
...
[demo] cover seed 5: In total, solved 30 / 30 (training 0.04299 s) -> ok
[demo] blocks seed 1: In total, solved 10 / 10 (training 0.33749 s) -> ok
...
[demo] blocks seed 5: In total, solved 10 / 10 (training 0.33956 s) -> ok
[demo] painting seed 1: In total, solved 30 / 30 (training 9.31079 s) -> ok
...
[demo] painting seed 5: In total, solved 30 / 30 (training 9.30958 s) -> ok
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ronuchit__LOFT_IROS_2021.git
cd ronuchit__LOFT_IROS_2021
docker build -t osrr/ronuchit__loft_iros_2021:demo .
docker run --rm osrr/ronuchit__loft_iros_2021:demo                       # 3 envs, seed 1
docker run --rm -e DEMO_SEEDS=5 osrr/ronuchit__loft_iros_2021:demo       # 3 envs, seeds 1-5
docker run --rm osrr/ronuchit__loft_iros_2021:demo \
    python main.py --env painting --start_seed 1 --num_seeds 1 --collect_data 0
```

On a host whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void` (no GPU needed).

## Limitations / notes

- Replicates the LOFT test success (100% on all three envs, as claimed in the README / paper). Baselines
  of the paper's comparison (e.g. other operator learners, GNN baselines) are not in this repository.
- Only the cover data regeneration (`--collect_data 1`) was tried; blocks/painting used the bundled data.
- PyBullet prints a stray `head_camera_depth_optical_frame` line while loading the Fetch URDF; harmless.
- pybullet 3.2.5 (2022) is used instead of a 2021 release because no older cp38 wheel exists.
