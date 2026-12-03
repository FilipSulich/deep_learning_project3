import json
import subprocess
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend


BLACKHOLE = '/dtu/blackhole/0f/233711/cyp/runs'

def specify_task_params(prediction_task, freeze_backbone):
    if freeze_backbone == 'true':
        FROZEN = 'frozen'
        FREEZE = 'true'
    else : 
        FROZEN = 'unfrozen'
        FREEZE = 'false'
    
    if prediction_task == 'classification':
        TASK = 'classification'
        METRIC = 'macro_MCC'
        DIRECTION = 'maximize'
    elif prediction_task == 'regression':
        TASK = 'regression'
        METRIC = 'macro_ST-RAE'
        DIRECTION = 'minimize'
        
    return TASK, FROZEN, FREEZE, METRIC, DIRECTION


def objective(trial, TASK, FROZEN, FREEZE, METRIC):
    out = Path(f'{BLACKHOLE}/tune_{FROZEN}/{TASK}_fp32/trial{trial.number}')
    overrides = [
        f'model.readout_lr={trial.suggest_float("readout_lr", 1e-4, 1e-2, log=True)}',
        f'train.batch_size={trial.suggest_categorical("batch_size", [8, 16, 32])}',
        f'train.weight_decay={trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}',
        f'readout.dropout={trial.suggest_float("dropout", 0.1, 0.6)}',
    ]
    if FREEZE == 'false':
        overrides.append(
            f'model.encoder_lr={trial.suggest_float("encoder_lr", 1e-7, 1e-4, log=True)}'
        )

    result = subprocess.run([
        'python', '-u', 'finetune.py',
        'model=atom_jepa', f'task={TASK}', 'seed=0', 'device=cuda',
        'eval_test=false', 'train.epochs=20',
        f'model.freeze_encoder={FROZEN}', 'model.precision=fp32',
        f'hydra.run.dir={out}', *overrides,
    ], check=False)
    if result.returncode != 0:
        raise optuna.TrialPruned()
    score = json.loads((out / 'validation_metrics.json').read_text())[METRIC]
    if score is None:
        raise optuna.TrialPruned()
    return score


def main(TASK, FROZEN, FREEZE, METRIC, DIRECTION):
    study = optuna.create_study(
        study_name=f'jepa_{TASK}_{FROZEN}_fp32',
        storage=JournalStorage(JournalFileBackend(f'optuna_{TASK}_{FROZEN}_fp32.log')),
        direction=DIRECTION,
        load_if_exists=True,
    )
    study.optimize(objective, TASK, FROZEN, FREEZE, METRIC, n_trials=24)


if __name__ == '__main__':
    prediction_task = 'regression'
    # prediction_task = 'classification'
    
    freeze_backbone = 'false'
    # freeze_backbone = 'true'
    
    TASK, FROZEN, FREEZE, METRIC, DIRECTION = specify_task_params(prediction_task, freeze_backbone)

    main(TASK, FROZEN, FREEZE, METRIC, DIRECTION)