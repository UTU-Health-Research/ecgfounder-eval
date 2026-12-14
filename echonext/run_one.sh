#!/bin/bash
# example command line:
#     ./run_one.sh 0 test.yml 500 res/full_finetune_0.csv

RUN_DIR=${HOME}/ecgfounder/ECGFounder
DATA_DIR=data

cd ${RUN_DIR}
python run_experiment.py --storage=${DATA_DIR} \
	--experiment-id=$1  --model-cp=${RUN_DIR}/checkpoints/$5 \
        --config=${RUN_DIR}/$2 --subsample-size=$3 \
	--report-file=${RUN_DIR}/$4

