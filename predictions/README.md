# Predictions

One file per workload with the test jobs, the last 20% of each trace, and the predicted runtime of every predictor. These files are enough to repeat all simulations.

| File | Workload |
|:--|:--|
| `Alibaba.parquet` | Alibaba PAI sample |
| `Alibaba-no-load-features.parquet` | The same jobs, with models trained without the load features and the submission time |
| `<cluster>-<month>.parquet` | One Helios cluster and month of 2020, for example `Venus-06.parquet` for June |

| Column | Meaning |
|:--|:--|
| `job_id`, `user` | Anonymized identifiers from the trace |
| `gpu_type` | GPU type on Alibaba, virtual cluster on Helios |
| `arrival_time` | Submission time |
| `runtime` | True runtime in seconds |
| `gpu_demand`, `num_cpu` | Requested GPUs and CPU cores. Per instance on Alibaba, per job on Helios |
| `num_inst` | Instances on Alibaba, nodes on Helios |
| `rf_num` to `cnn_lstm_cat_seq` | Runtime in seconds predicted by the 18 learned predictors |
| `median` | Median runtime of the training jobs |
| `user_mean` | Mean runtime of the user's training jobs |
| `user_last2` | Mean runtime of the user's last two finished jobs |

Predictor names combine a model with its input.

| Part | Meaning |
|:--|:--|
| `rf`, `xgb`, `lgbm` | Random Forest, XGBoost, LightGBM |
| `cnn`, `lstm`, `cnn_lstm` | Neural networks |
| `num` | Numeric features only |
| `cat` | Numeric and categorical features |
| `seq` | Input window of ten consecutive jobs |

The terms of the two source traces apply to these files, see [data/README.md](../data/README.md).
