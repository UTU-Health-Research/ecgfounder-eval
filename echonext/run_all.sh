#!/bin/sh

EXID=0

# use full dataset
DS_SIZE=-1

# use limited dataset
#DS_SIZE=3000
#DS_SIZE=1000
#DS_SIZE=500
#DS_SIZE=100

# finetune
./run_one.sh ${EXID} test.yml ${DS_SIZE} res/full_finetune_${EXID}.csv 12_lead_ECGFounder.pt

# train from scratch   (ECGFounder_blank.pt is randomly initialized)
#./run_one.sh ${EXID} from_scratch.yml ${DS_SIZE} res/from_scratch_${EXID}.csv ECGFounder_blank.pt

# small dataset config to address instability
#./run_one.sh ${EXID} from_scratch_small.yml ${DS_SIZE} res/from_scratch_100_${EXID}.csv ECGFounder_blank.pt

# resnet training - blank model not used
#./run_one.sh ${EXID} resnet.yml ${DS_SIZE} res/resnet_100_${EXID}.csv  resnet/

