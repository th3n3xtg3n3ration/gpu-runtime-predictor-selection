# Reproducing the results

Run all commands from the repository root, in the environment described in the [README](../README.md#quick-start). Use `requirements-lock.txt`.

## Steps

The scripts are numbered in the order of the study. The output of every step is included, so each step can be run on its own.

| Script | What it does | Writes |
|:--|:--|:--|
| `01_predict_alibaba.py` | Predicts the Alibaba test jobs with the trained models | `predictions/Alibaba.parquet` |
| `02_train_alibaba_no_load_features.py` | Trains the Alibaba predictors without the load features | `predictions/Alibaba-no-load-features.parquet` |
| `03_train_helios.py` | Trains the predictors on one Helios cluster and month | `predictions/<cluster>-<month>.parquet` |
| `04_simulate.py` | Schedules every workload with every policy at every load | `results/simulations.csv` |
| `05_evaluate.py` | Computes metrics, alignment and selection loss, and tests the hypotheses | `results/*.csv` |
| `06_robustness.py` | Repeats the study with one setting changed at a time | `results/robustness*.csv` |
| `07_all_instances.py` | Places every instance of the Alibaba jobs | `results/all_instances*.csv` |
| `08_make_tables.py` | Writes the tables of the paper | `results/tables/` |
| `09_make_figures.py` | Draws the figures of the paper | `results/figures/` |
| `10_compare_traces.py` | Compares Alibaba with Helios, exploratory | `results/trace_*.csv` |
| `check_simulator.py` | Compares the fast simulator with the original one, job by job | Screen only |

Steps 4, 6, 7 and 10 accept `--workers` to set the number of parallel processes. Step 3 is run once for each workload:

```bash
for cluster in Venus Uranus Saturn Earth; do
  for month in 5 6 7 8; do
    python scripts/03_train_helios.py $cluster $month
  done
done
```

## Where each result of the paper comes from

| Paper | File |
|:--|:--|
| Workloads | `results/tables/tab_workloads.tex` |
| Exploration workloads | `results/tables/tab_explore.tex` |
| Confirmation workloads, mean and single values | `results/tables/tab_confirm.tex`, `tab_confirm_all.tex` |
| What an operator gets | `results/tables/tab_operator.tex` |
| Robustness | `results/tables/tab_robust.tex` |
| Hypotheses H1 and H2 | Printed by `05_evaluate.py` |
| Supplement S1, hyperparameters | `configs/hyperparameters.json` |
| Supplement S2, confirmation workloads under backlog | `results/confirmation_backlog.csv` |
| Supplement S3, all instances placed | `results/all_instances.csv` |
| Comparison of the two traces, table | `results/tables/tab_traces.tex`, from `results/exploration.csv`, `results/all_instances.csv` and `results/trace_changes.csv` |
| Comparison of the two traces, supplement S5 | `results/trace_traits.csv`, `results/trace_changes.csv` |
| Alibaba without load features, supplement S4 | `results/robustness.csv`, `results/all_instances.csv`, and for the second training `results/one_instance_retrained.csv`, `results/all_instances_retrained.csv` |

`results/metrics.csv` holds all nine metrics of every predictor on every workload.

## What is exact and what is not

- **Simulations, tables and statistics** are deterministic. Steps 4 to 8 give the stored values again, apart from floating-point rounding.
- **Predictions from the trained models** in step 1 can differ slightly in the last digits between machines.
- **Training** in steps 2 and 3 uses a fixed seed, but it is not always repeatable. The neural networks were trained on an Apple GPU, where the result of an LSTM also depends on the models trained before it in the same process. Another device or PyTorch version gives different models as well. We repeated two workloads. All 18 predictors of `Venus-06` came out identical. On Alibaba without load features, the tree models and CNNs came out identical and the models with LSTM layers did not.
- **Effect of retraining.** On Alibaba without load features, the alignments with one instance per job are not stable. The stored values lie between 0.09 and 0.35, and after retraining they lie between 0.31 and 0.73. With all instances placed, the GPU-weighted score stays ahead of every other metric (0.83 stored, 0.86 retrained, next best 0.51 and 0.56). The values of the second training are stored in `results/one_instance_retrained.csv` and `results/all_instances_retrained.csv`. No script writes these two files again, because the second training itself is not repeatable.
- **Hyperparameter search.** The search functions are in `src/tuning.py`, the search spaces in `configs/models.yaml` and the chosen values in `configs/hyperparameters.json`. The search was run on Alibaba only, and no script here repeats it.

## Names in the files

- Workloads are named by cluster and month, for example `Venus-06`. The suffix `-no-top-user` means that users with more than half of the test jobs are left out.
- Policies are `fifo`, `true_runtime` and `fewest_gpus`, and otherwise the predictor that orders the queue. [predictions/README.md](../predictions/README.md) explains the predictor names.
