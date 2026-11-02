# FedMedFusion

Federated hierarchical multi-task learning for label-heterogeneous chest
X-ray diagnosis. Clients do not share a label set: one source dataset
diagnoses COVID-19, Normal, Lung Opacity, and Viral Pneumonia; the other
diagnoses Normal and Pneumonia. The method shares a backbone and a coarse
{Normal, Pneumonia, COVID} head through FedAvg, and keeps a fine-grained head
local to each client.

## Experiments

Four clients (A1, A2 from COVID-19 Radiography; B1, B2 from Mooney Pneumonia),
created by a Dirichlet(alpha=0.5) split of each source dataset.

| Experiment | Description |
|---|---|
| `main_hierarchical` | Proposed method: shared backbone + coarse head (FedAvg), local fine heads |
| `baseline_fedavg_plain` | Standard FedAvg, one global backbone + coarse head, coarse task only |
| `baseline_fedprox` | FedProx (mu=0.01) on the same single-head model, coarse task only |
| `baseline_local_only` | Each client trains alone, no federation (lower bound) |

Every experiment is run with five seeds (42, 123, 2024, 7, 99). Mean and
standard deviation are reported across seeds; paired tests are run across seeds.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the datasets with kagglehub or from the sources below, then set
their locations:

- COVID-19 Radiography Database: `tawsifurrahman/covid19-radiography-database`
- Chest X-Ray Pneumonia (Mooney): `paultimothymooney/chest-xray-pneumonia`

```bash
export COVID_DIR=/path/to/COVID-19_Radiography_Dataset
export PNEUMONIA_DIR=/path/to/chest_xray
```

## Run order

```bash
# 1. Build the four non-IID client manifests (fixed partition seed, run once)
python3 src/data_prep.py

# 2. Train and evaluate every experiment and seed, then build the summary table.
#    Resumable: any experiment/seed with an existing test_metrics.csv is skipped.
python3 src/run_all_experiments.py

# 3. Statistics: paired tests across seeds with Holm-Bonferroni correction
python3 src/stats_analysis.py
```

To re-score existing checkpoints after a metric change without retraining:

```bash
python3 src/reevaluate_all.py
python3 src/run_all_experiments.py   # rebuilds tables; skips training
python3 src/stats_analysis.py
```

## Outputs

- `outputs/final_comparison_table.csv`: mean and std per experiment and client
- `outputs/all_runs_raw.csv`: every per-seed result
- `outputs/significance_tests_corrected.csv`: paired tests with Cohen's d_z and Holm-corrected p-values
- `outputs/data_audit.csv`, `outputs/class_balance_4clients.png`: client class balance
- `outputs/<experiment>/seed_<N>/figures/`: confusion matrices and training curves

## Notes on the metrics

- Classes are weighted in the cross-entropy loss using balanced weights computed
  from each client's own training split (`cfg.USE_CLASS_WEIGHTS`). The same weighting
  is used for every method.
- Macro-F1 is computed over the labels that appear in a client's ground truth or
  predictions. Clients B1 and B2 have no COVID images, so the coarse macro-F1 on
  those clients is not comparable to A1 and A2.
- Balanced accuracy is reported alongside accuracy because class sizes are uneven.
- Test sets are small (about 298 images for B1 and 580 for B2 at a 15% split), so
  one image changes B1 accuracy by about 0.3 points.

## Project layout

```
config.py                       # paths (env vars), hyperparameters, client and label setup
RELATED_WORK.md                 # draft related-work section (citations to be verified)
requirements.txt
src/
  data_prep.py                  # builds the four client manifests and the class-balance audit
  datasets.py                   # PyTorch dataset for any client
  model.py                      # FedMedModel (method) and PlainFedAvgModel (single-head baselines)
  federated.py                  # FedAvg, class weights, training and evaluation loops
  train.py                      # main method (--seed)
  train_baseline_fedavg.py      # plain FedAvg (--seed)
  train_baseline_fedprox.py     # FedProx (--seed)
  train_baseline_local.py       # local-only (--seed)
  evaluate.py                   # test-set evaluation (--experiment --seed)
  run_all_experiments.py        # trains, evaluates, builds the summary table
  reevaluate_all.py             # re-scores checkpoints without retraining
  stats_analysis.py             # paired tests, Holm correction, effect sizes
```
