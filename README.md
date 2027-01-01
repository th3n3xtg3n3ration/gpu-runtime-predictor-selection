<div align="center">

# Choosing a Runtime Predictor for GPU Cluster Scheduling

**Lower prediction error does not mean better scheduling.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data: Alibaba PAI and Helios](https://img.shields.io/badge/Data-Alibaba_PAI_and_Helios-FF6A00)](data/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Cite this work](https://img.shields.io/badge/Cite-CITATION.cff-blue)](CITATION.cff)

[Main finding](#main-finding) · [Results](#results) · [Quick start](#quick-start) · [Reproducing the results](docs/REPRODUCING.md) · [Limitations](#scope-and-limitations) · [Citation](#citation)

</div>

This repository holds the code, predictions and results of the study

> **How to Choose a Runtime Predictor for Shortest-Job-First Scheduling in GPU Clusters**
> Hasan Uğur Çelebi and Onur Demir, Yeditepe University
> ORCID of Hasan Uğur Çelebi: [0000-0002-7184-1160](https://orcid.org/0000-0002-7184-1160)
> Manuscript in preparation, not yet published

## Overview

Shared GPU clusters can finish jobs sooner on average by running the shortest job first. The scheduler does not know how long a job will take, so a model predicts it. Several models are usually available, and one of them has to be chosen.

This study asks which metric should make that choice. It trains up to 18 predictors on each of 17 workloads from two production traces, schedules the same jobs with each predictor in a simulated cluster of 256 GPUs, and checks which metric ranks the predictors as the schedules do.

```mermaid
flowchart LR
    A[Alibaba PAI and<br/>Helios traces] --> B[18 runtime<br/>predictors]
    B --> C[9 metrics]
    B --> D[Shortest-job-first<br/>simulation]
    C --> E[Which metric picks<br/>a good predictor?]
    D --> E
```

## Main finding

**The mean absolute error is a poor guide for choosing a predictor. Metrics that give long jobs more weight are better ones.**

On all 12 confirmation workloads, the predictor with the lowest mean absolute error was not the one that reduced completion time the most.

The study evaluates the **GPU-weighted score**. It asks how close the predicted order comes to the best order when the jobs wait in front of one server, and counts the GPUs that each job holds. It needs only the predictions, the true runtimes and the GPU requests, and no simulator.

```text
score = (C_arrival - C_predicted) / (C_arrival - C_best)
```

`C` is the total completion time when each job takes its runtime times its GPUs. The score is 1 for the best order and 0 for arrival order. The SPT score is the same without the GPUs.

<p align="center">
  <img src="results/figures/fig_confirm.png" width="760" alt="Alignment and selection loss of the nine metrics on the 12 confirmation workloads">
</p>

## Results

Mean over 12 confirmation workloads that were set aside before the hypotheses were tested, at moderate load, with 95% bootstrap intervals.

| Metric used to choose | Alignment | Selection loss (points) |
|:--|--:|--:|
| Mean absolute error (MAE) | −0.02 [−0.26, 0.21] | 31.1 [11.1, 61.8] |
| Spearman rank correlation | 0.19 [−0.04, 0.42] | 13.8 [3.9, 25.7] |
| Root mean squared error (RMSE) | 0.38 [0.16, 0.62] | 4.5 [1.6, 7.9] |
| Pearson correlation | 0.68 [0.54, 0.81] | 4.4 [1.8, 7.7] |
| SPT score | 0.72 [0.61, 0.82] | 3.5 [1.0, 6.9] |
| **GPU-weighted score** | **0.86** [0.80, 0.91] | **3.0** [1.1, 6.5] |

- **Alignment** is the rank correlation between the metric and the reduction in mean job completion time, across the predictors. 1 means that the metric ranks the predictors exactly as the schedules do.
- **Selection loss** is the reduction that is given up, in percentage points, by using the predictor that the metric ranks first.

Two results limit the finding. The GPU-weighted score ranks predictors better than RMSE, but for picking a single predictor it was not reliably better (difference 1.5 points, interval −1.2 to 4.9). Running the job with the fewest GPUs first, without any prediction, already reduces completion time by 65.7% on average, against 70.4% for the predictor picked with the score. With 12 workloads this difference is not reliable either.

All tables are in [results/tables](results/tables), and all values behind them are in the CSV files in [results](results).

## Quick start

```bash
git clone https://github.com/th3n3xtg3n3ration/gpu-runtime-predictor-selection.git
cd gpu-runtime-predictor-selection

python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-lock.txt    # exact versions behind the results

python -m pytest tests                  # unit tests
python scripts/05_evaluate.py           # metrics and hypothesis tests from the stored simulations
python scripts/08_make_tables.py        # tables of the paper
python scripts/09_make_figures.py       # figures of the paper
```

Nothing has to be downloaded or trained for these steps. [docs/REPRODUCING.md](docs/REPRODUCING.md) explains how to repeat the simulations and the training.

To score your own predictor:

```python
import numpy as np
from src.scores import gpu_weighted_score

predicted = np.array([120.0, 30.0, 900.0])   # seconds, jobs in arrival order
runtime = np.array([100.0, 45.0, 1200.0])
gpus = np.array([1.0, 1.0, 8.0])

print(gpu_weighted_score(predicted, runtime, gpus))   # 1.0, the jobs are in the best order
```

## Repository structure

```text
├── configs/      hyperparameters, search spaces and data paths
├── data/         the two traces, with their sources and terms
├── docs/         protocol of the study and guide to reproducing it
├── models/       trained Alibaba models
├── predictions/  test jobs of every workload with all predicted runtimes
├── results/      simulation results, tables and figures
├── scripts/      numbered steps of the study
├── src/          features, models, metrics and cluster simulators
└── tests/        unit tests
```

## Workloads

| Trace | Workloads | Role |
|:--|:--|:--|
| Alibaba PAI, 2020 | 1 | Exploration |
| Helios, four clusters, June 2020 | 4 | Exploration |
| Helios, four clusters, May, July and August 2020 | 12 | Confirmation |

The hypotheses were written down after the exploration and before the confirmation results were read. [docs/PROTOCOL.md](docs/PROTOCOL.md) holds this record with all deviations.

## Scope and limitations

- **Simulation.** All results come from a simulator. Jobs are not preempted, and each job runs on one node. The absolute reductions should not be carried over to a real system.
- **Load.** Arrival times are rescaled to reach a chosen load. Moderate load is the mean over offered loads of 1.2, 1.5 and 2.
- **Predictors.** The models are tuned on Alibaba and not on Helios, and each is trained with one random seed. The study compares metrics, not model families.
- **Load features.** Three features use the recorded runtimes of other jobs, which a real scheduler would not know. They were removed, together with the submission time, as a check on Alibaba only.
- **Generality.** The confirmation workloads come from four clusters of one operator in one year.

## Relation to the thesis

The study grew out of the first author's [MSc thesis](https://github.com/th3n3xtg3n3ration/alibaba-gpu-cluster-runtime-prediction-and-scheduling), submitted to Yeditepe University in September 2026 (YÖK National Thesis Center, Thesis No. 1043622). The Alibaba predictors here come from a corrected version of the thesis pipeline, and the simulated cluster and loads differ, so the numbers in the two repositories are not the same. The Helios experiments, the two scores and the comparison of metrics are new.

## Citation

The article is not published yet. Until then, please cite this repository. GitHub offers the reference under **Cite this repository**.

```bibtex
@misc{celebi2027predictor,
  author = {{\c{C}}elebi, Hasan U{\u{g}}ur and Demir, Onur},
  title  = {How to Choose a Runtime Predictor for Shortest-Job-First Scheduling in {GPU} Clusters: Code and Results},
  year   = {2027},
  url    = {https://github.com/th3n3xtg3n3ration/gpu-runtime-predictor-selection}
}
```

Please also cite the sources of the data:

```bibtex
@inproceedings{weng2022mlaas,
  author    = {Weng, Qizhen and Xiao, Wencong and Yu, Yinghao and Wang, Wei and Wang, Cheng and He, Jian and Li, Yong and Zhang, Liping and Lin, Wei and Ding, Yu},
  title     = {{MLaaS} in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous {GPU} Clusters},
  booktitle = {19th USENIX Symposium on Networked Systems Design and Implementation (NSDI 22)},
  year      = {2022}
}

@inproceedings{hu2021characterization,
  author    = {Hu, Qinghao and Sun, Peng and Yan, Shengen and Wen, Yonggang and Zhang, Tianwei},
  title     = {Characterization and Prediction of Deep Learning Workloads in Large-Scale {GPU} Datacenters},
  booktitle = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC '21)},
  year      = {2021},
  doi       = {10.1145/3458817.3476223}
}
```

## License

The code is released under the [MIT License](LICENSE). The trace data keep their own terms, both in `data/` and in the job records in `predictions/`. The Alibaba sample is shared for research and study, and the Helios trace is licensed under CC BY 4.0. See [data/README.md](data/README.md).

## Acknowledgements

We thank the Alibaba Cluster Trace Program and the authors of Helios for making their traces available.
