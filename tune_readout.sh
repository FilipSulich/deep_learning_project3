#!/bin/bash
#BSUB -q gpua100
#BSUB -J conf10[1-2]
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o /dtu/blackhole/0f/233711/cyp/outputs/seed_%J_%I.out
#BSUB -e /dtu/blackhole/0f/233711/cyp/outputs/seed_%J_%I.err
set -uo pipefail

cd /zhome/ad/3/233711/deep_learning_project3
source .venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME="$PWD/.hf_cache"
nvidia-smi

ARMS=(linear mlp custom)
LRS=(2.41e-4 1e-3)
TASKS=(regression classification)
SEEDS=(0 1 2)

i=$((LSB_JOBINDEX - 1))
ARM=${ARMS[$((   i        % 3 ))]}
LR=${LRS[$((   ( i /  3 ) % 2 ))]}
SEED=${SEEDS[$(( ( i /  6 ) % 3 ))]}
TASK=${TASKS[$((  i / 18       ))]}

OUT=/dtu/blackhole/0f/233711/cyp/runs/readout_seeds/$TASK/${ARM}_lr${LR}/seed$SEED

python -u finetune.py \
  model=atom_jepa readout=$ARM task=$TASK \
  seed=$SEED device=cuda eval_test=false \
  model.precision=fp32 model.freeze_encoder=false \
  train.epochs=15 \
  model.encoder_lr=1.03e-5 \
  model.readout_lr=$LR \
  train.batch_size=8 \
  train.weight_decay=7.47e-6 \
  hydra.run.dir=$OUT
