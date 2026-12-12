# LOFT (Learning Symbolic Operators for Task and Motion Planning, IROS 2021) - headless CPU demo.
#
# Build:   docker build -t osrr/ronuchit__loft_iros_2021:demo .
#
# Run the demo (learns operators from the bundled demonstrations in data/ and plans on the
# test problems of all three environments: cover, blocks, painting; prints
# "[demo] RESULT: PASS" when every environment solves all of its test problems):
#          docker run --rm osrr/ronuchit__loft_iros_2021:demo
#
# Options (environment variables of docker/run_demo.sh):
#          -e DEMO_ENVS="cover painting"   environments to run       [cover blocks painting]
#          -e DEMO_SEEDS=3                 number of seeds per env    [1]
#          -e DEMO_START_SEED=1            first seed                 [1]
#
# Upstream entry point (single environment, as in run.sh):
#          docker run --rm osrr/ronuchit__loft_iros_2021:demo \
#              python main.py --env blocks --start_seed 1 --num_seeds 1 --collect_data 0
#
# CPU only: on a host whose default Docker runtime is nvidia add -e NVIDIA_VISIBLE_DEVICES=void.

FROM python:3.8-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/opt/ndr_parent

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Dependencies of requirements.txt, pinned to versions of the paper's era (early 2021).
# pyperplan is pinned to the last commit before the paper (upstream installs @main);
# NDR (https://github.com/tomsilver/ndr, not pip-installable) is cloned onto PYTHONPATH.
# gym 0.18 is an sdist whose metadata newer `wheel` releases reject, so wheel is pinned first;
# pybullet 3.2.5 is the oldest release with a prebuilt cp38 wheel.
RUN pip install "setuptools==57.5.0" "wheel==0.37.1" \
    && pip install "numpy==1.19.5" "scipy==1.6.3" "matplotlib==3.3.4" "pybullet==3.2.5" \
        "pillow==7.2.0" "imageio==2.9.0" "scikit-image==0.18.3" "gym==0.18.0" "pddlgym==0.0.4" \
        "git+https://github.com/aibasel/pyperplan@ec559e8070ce1f598d57e17b8b3237eb035ed73c#egg=pyperplan" \
    && git clone https://github.com/tomsilver/ndr /opt/ndr_parent/ndr \
    && git -C /opt/ndr_parent/ndr checkout 77311ceb9ec3ff61b8062a18fd42daeb5a9cb5b7 \
    && rm -rf /opt/ndr_parent/ndr/.git

RUN useradd -m -u 1000 loft
COPY --chown=loft:loft . /loft
WORKDIR /loft
USER loft

CMD ["bash", "/loft/docker/run_demo.sh"]
