#!/usr/bin/env bash
# Run every experiment in parallel; resumable (finished runs are skipped).  Usage: bash run_all.sh [N_PARALLEL]
set -e
cd "$(dirname "$0")"
N=${1:-$(python -c "import os;print(max(1,(os.cpu_count() or 2)-2))")}
export SUMO_HOME=$(python -c "import sumo;print(sumo.SUMO_HOME)")
[ -d net ] || python gen_net.py
python make_jobs.py > jobs.txt
echo "$(wc -l < jobs.txt) jobs, $N parallel"
cat jobs.txt | xargs -P "$N" -L 1 sh -c 'python run_experiment.py "$@" 2>&1 | grep -v "^Using libsumo" ' sh
python aggregate.py
