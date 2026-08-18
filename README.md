# FedMedFusion

Federated hierarchical multi-task learning for label-heterogeneous chest
X-ray diagnosis, with full experimental comparison against baselines —
ready for a JHIR-style results section.

## What this now includes (v2)

- **4 non-IID clients**: COVID-19 Radiography Database split into 2
  non-IID sub-clients (A1, A2), Mooney Pneumonia split into 2 non-IID
  sub-clients (B1, B2), using a Dirichlet(alpha=0.5) partition per class —
  a realistic simulation of multiple hospitals per disease type.
- **Your method** (`main_hierarchical`): shared backbone + shared coarse
  head aggregated via FedAvg, personalized fine heads kept local per client.
- **Baseline 1** (`baseline_fedavg_plain`): standard textbook FedAvg, one
  global model, no personalization — the "naive FL" comparison point.
- **Baseline 2** (`baseline_local_only`): each client trains fully
  independently, no federation at all — the lower bound.
- **3 seeds** (42, 123, 2024) for every experiment, aggregated into
  mean ± std — no more single-run numbers.
- `RELATED_WORK.md` — draft related-work section positioning against
  DMFL_Net and federated-transfer-learning CXR papers.

## Folder structure

```
FedMedFusion/
  config.py                      # paths, hyperparams, client/label setup — EDIT PATHS HERE
  RELATED_WORK.md                # draft related-work section for the paper
  src/
    data_prep.py                  # scans data, splits into 4 non-IID clients
    datasets.py                    # generic PyTorch Dataset for any client
    model.py                        # FedMedModel (yours) + PlainFedAvgModel (baseline 1)
    federated.py                     # FedAvg aggregation + train/eval for both model types
    train.py                          # MAIN METHOD training (--seed N)
    train_baseline_fedavg.py           # BASELINE 1 training (--seed N)
    train_baseline_local.py             # BASELINE 2 training (--seed N)
    evaluate.py                          # test-set eval for any experiment (--experiment --seed)
    run_all_experiments.py                # runs everything + builds final comparison table
  data/                                    # per-client manifests (written by data_prep.py)
  outputs/
    <experiment_name>/
      seed_<N>/
        checkpoints/, logs/, figures/
    all_runs_raw.csv                        # every individual run's test metrics
    final_comparison_table.csv               # mean +/- std per method per client — USE THIS TABLE
    data_audit.csv, class_balance_4clients.png
```

## Setup

```bash
cd FedMedFusion
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Before running: edit `config.py`

Set `COVID_DIR` and `PNEUMONIA_DIR` to your actual dataset paths (already
pre-filled with what you had working before).

## Run order

```bash
# 1. Build the 4 non-IID client manifests (run once)
python3 src/data_prep.py

# 2. Run EVERYTHING: 3 experiments x 3 seeds = 9 full training runs,
#    each followed by evaluation, finishing with one aggregated table.
#    This is the "one more evening of runtime" step -- it's genuinely long
#    (9x the training you did before). Let it run overnight if needed.
python3 src/run_all_experiments.py
```

If it gets interrupted, just re-run `run_all_experiments.py` — it skips any
experiment/seed combo that already has a `test_metrics.csv`, so it resumes
where it left off.

### Running pieces individually (optional)

```bash
# just your method, one seed
python3 src/train.py --seed 42
python3 src/evaluate.py --experiment main_hierarchical --seed 42

# just the plain FedAvg baseline, one seed
python3 src/train_baseline_fedavg.py --seed 42
python3 src/evaluate.py --experiment baseline_fedavg_plain --seed 42

# just the local-only baseline, one seed
python3 src/train_baseline_local.py --seed 42
python3 src/evaluate.py --experiment baseline_local_only --seed 42
```

## What you get for the paper

- **`outputs/final_comparison_table.csv`** — the core results table:
  mean ± std coarse/fine accuracy and F1 for your method vs. both
  baselines, per client, across 3 seeds. This is your Table 1/2.
- **`outputs/all_runs_raw.csv`** — every individual seed's numbers, in case
  a reviewer asks for per-seed transparency or you want to compute
  significance tests (e.g., paired t-test between your method and each
  baseline).
- **`outputs/<experiment>/seed_<N>/figures/`** — confusion matrices per
  client per seed.
- **`outputs/class_balance_4clients.png`** — shows the non-IID Dirichlet
  split, good for a "data heterogeneity" figure in your methodology
  section.
- **`RELATED_WORK.md`** — drop straight into your paper draft, verify
  citations before submitting.

## When you're ready to push to git

```bash
cd FedMedFusion
git init
cat > .gitignore << 'EOF'
venv/
data/*.csv
outputs/*/*/checkpoints/*.pt
__pycache__/
.DS_Store
EOF
git add .
git commit -m "Full experiment suite: main method + 2 baselines, 3 seeds, 4 non-IID clients"
git remote add origin <your-repo-url>
git push -u origin main
```

Come back once `final_comparison_table.csv` looks good and I'll help you
draft the full paper (abstract, methodology, results section using this
exact table, discussion) around it.
