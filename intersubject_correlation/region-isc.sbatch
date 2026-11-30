#!/bin/bash
ml conda
conda activate pyfmri

python ./region_ISC.py "$SLURM_ARRAY_TASK_ID" --verbose