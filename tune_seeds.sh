#!/bin/bash
#BSUB -q gpua100
#BSUB -J fine_tune[1-3]
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o /dtu/blackhole/0f/233711/cyp/outputs/seeds_weights_%J_%I.out
#BSUB -e /dtu/blackhole/0f/233711/cyp/outputs/seeds_weights_%J_%I.err
set -uo pipefail

cd /zhome/ad/3/233711/deep_learning_project3
source .venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME="$PWD/.hf_cache"
nvidia-smi


# in this class we fine-tune the final model for both prediction tasks, using optimal configurations below:

TASK=regression
ARGS="model.freeze_encoder=false model.encoder_lr=1.03e-5 model.readout_lr=2.41e-4 train.batch_size=8 train.weight_decay=7.47e-6 readout.dropout=0.342"

# TASK=classification
# ARGS="model.freeze_encoder=false model.readout_lr=7.80e-4 train.batch_size=32 train.weight_decay=7.78e-5 readout.dropout=0.143"


SEED=$((LSB_JOBINDEX - 1))
OUT=/dtu/blackhole/0f/233711/cyp/runs/new_final/classification/seed$SEED

python -u finetune.py \
  model=atom_jepa readout=mlp task=$TASK \
  seed=$SEED device=cuda eval_test=true \
  model.precision=fp32 train.epochs=20 \
  $ARGS\ hydra.run.dir=$OUT