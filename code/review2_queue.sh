#!/usr/bin/env bash
# run the second-round analyses one after another once the Q1 retrain exits
cd "$(dirname "$0")"
while [ ! -f ../study_data/review2/R2_Q1_RESULTS.json ]; do sleep 30; done
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python review2_extra.py --what context external interchange > ../study_data/review2/extra.log 2>&1
python review2_component_split.py > ../study_data/review2/component_split.log 2>&1
echo queue-done >> ../study_data/review2/extra.log
