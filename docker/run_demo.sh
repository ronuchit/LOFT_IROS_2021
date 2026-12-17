#!/usr/bin/env bash
# Headless LOFT demo: for each environment, learn symbolic operators from the bundled
# demonstrations (data/<env>.p) and plan on the environment's test problems with the
# learned operators (main.py). Prints "[demo] RESULT: PASS" if every run solves all of
# its test problems, "[demo] RESULT: FAIL" otherwise (exit code 0 / 1).
# Environment variables: DEMO_ENVS [cover blocks painting], DEMO_SEEDS [1], DEMO_START_SEED [1],
# DEMO_LOG_DIR [new temporary directory].
set -u

ENVS="${DEMO_ENVS:-cover blocks painting}"
SEEDS="${DEMO_SEEDS:-1}"
START_SEED="${DEMO_START_SEED:-1}"
LOG_DIR="${DEMO_LOG_DIR:-$(mktemp -d)}"
mkdir -p "${LOG_DIR}"
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." || exit 1

status=0
summary=""
for env in ${ENVS}; do
    for seed in $(seq "${START_SEED}" $((START_SEED + SEEDS - 1))); do
        log="${LOG_DIR}/${env}_seed${seed}.log"
        echo "[demo] env=${env} seed=${seed}"
        python main.py --env "${env}" --start_seed "${seed}" --num_seeds 1 --collect_data 0 2>&1 | tee "${log}" \
            | grep -E "Loaded|Done training|In total|Total time|Error|Traceback"
        line="$(grep -E "^In total, solved" "${log}" | tail -n 1)"
        train="$(grep -oE "Done training approach in [0-9.]+" "${log}" | awk '{print $NF}')"
        if [[ "${line}" =~ solved\ ([0-9]+)\ /\ ([0-9]+) ]] && [[ "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
            res="ok"
        else
            res="FAILED"
            status=1
        fi
        summary+="[demo] ${env} seed ${seed}: ${line:-no result} (training ${train:-?} s) -> ${res}"$'\n'
    done
done

echo
printf "%s" "${summary}"
echo "[demo] logs in ${LOG_DIR}"
if [[ ${status} -eq 0 ]]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
fi
exit ${status}
