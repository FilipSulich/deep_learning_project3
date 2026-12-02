# --- Baseline selection: four shipped baselines at default settings, seed 42  (8 jobs) 
bsub -env "MODEL=morgan_mlp, OVERRIDES=task=regression seed=42" < finetune.sh
bsub -env "MODEL=morgan_mlp, OVERRIDES=task=classification seed=42" < finetune.sh
bsub -env "MODEL=rdkit_mlp, OVERRIDES=task=regression seed=42" < finetune.sh
bsub -env "MODEL=rdkit_mlp, OVERRIDES=task=classification seed=42" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=42" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=42" < finetune.sh
bsub -env "MODEL=morgan_rdkit_lgbm, OVERRIDES=task=regression seed=42" < finetune.sh
bsub -env "MODEL=morgan_rdkit_lgbm, OVERRIDES=task=classification seed=42" < finetune.sh

# --- Regression - defaults (dropout 0.1)  (3 jobs) -----------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2" < finetune.sh

# --- Regression - dropout  (9 jobs) --------------------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5" < finetune.sh

# --- Regression - depth (Linear layers)  (9 jobs) ------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 readout.num_layers=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 readout.num_layers=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 readout.num_layers=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 readout.num_layers=4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 readout.num_layers=4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 readout.num_layers=4" < finetune.sh

# --- Regression - readout learning rate  (9 jobs) ------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 model.readout_lr=1e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 model.readout_lr=1e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 model.readout_lr=1e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 model.readout_lr=3e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 model.readout_lr=3e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 model.readout_lr=3e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 model.readout_lr=3e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 model.readout_lr=3e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 model.readout_lr=3e-3" < finetune.sh

# --- Regression - weight decay  (9 jobs) ---------------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 train.weight_decay=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 train.weight_decay=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 train.weight_decay=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 train.weight_decay=1e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 train.weight_decay=1e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 train.weight_decay=1e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 train.weight_decay=1e-1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 train.weight_decay=1e-1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 train.weight_decay=1e-1" < finetune.sh

# --- Regression - hidden width  (9 jobs) ---------------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 readout.hidden_dim=1024" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 readout.hidden_dim=1024" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 readout.hidden_dim=1024" < finetune.sh

# --- Regression - batch size  (9 jobs) -----------------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 train.batch_size=16" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 train.batch_size=16" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 train.batch_size=16" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 train.batch_size=32" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 train.batch_size=32" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 train.batch_size=32" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 train.batch_size=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 train.batch_size=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 train.batch_size=128" < finetune.sh

# --- Regression - Morgan fingerprint resolution and encoding  (6 jobs) ---
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 model.morgan.n_bits=2048" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 model.morgan.n_bits=2048" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 model.morgan.n_bits=2048" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.5 model.morgan.use_counts=false" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.5 model.morgan.use_counts=false" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.5 model.morgan.use_counts=false" < finetune.sh

# --- Regression - remaining cells of the width x dropout grid  (9 jobs) --
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.1 readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.1 readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.1 readout.hidden_dim=128" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.1 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.1 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.1 readout.hidden_dim=256" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=0 readout.dropout=0.1 readout.hidden_dim=1024" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=1 readout.dropout=0.1 readout.hidden_dim=1024" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=regression seed=2 readout.dropout=0.1 readout.hidden_dim=1024" < finetune.sh

# --- Classification - defaults  (3 jobs) ---------------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2" < finetune.sh

# --- Classification - dropout  (9 jobs) ----------------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 readout.dropout=0.3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 readout.dropout=0.5" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 readout.dropout=0.5" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 readout.dropout=0.5" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 readout.dropout=0.7" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 readout.dropout=0.7" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 readout.dropout=0.7" < finetune.sh

# --- Classification - depth (Linear layers)  (9 jobs) --------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 readout.num_layers=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 readout.num_layers=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 readout.num_layers=1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 readout.num_layers=2" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 readout.num_layers=4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 readout.num_layers=4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 readout.num_layers=4" < finetune.sh

# --- Classification - readout learning rate  (9 jobs) --------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 model.readout_lr=1e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 model.readout_lr=1e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 model.readout_lr=1e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 model.readout_lr=3e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 model.readout_lr=3e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 model.readout_lr=3e-4" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 model.readout_lr=3e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 model.readout_lr=3e-3" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 model.readout_lr=3e-3" < finetune.sh

# --- Classification - weight decay  (6 jobs) -----------------------------
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 train.weight_decay=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 train.weight_decay=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 train.weight_decay=0.0" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=0 train.weight_decay=1e-1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=1 train.weight_decay=1e-1" < finetune.sh
bsub -env "MODEL=morgan_rdkit_mlp, OVERRIDES=task=classification seed=2 train.weight_decay=1e-1" < finetune.sh