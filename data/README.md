# Data

The study uses two public traces of production GPU clusters. Both were recorded in 2020.

## Alibaba PAI

`alibaba_cluster_trace/pai_job_no_estimate_100K.csv` is the 100,000-job sample that Alibaba distributes with the simulator of its trace `cluster-trace-gpu-v2020`.

- Source: <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020>
- Paper: Weng et al., *MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters*, NSDI 2022
- Terms: the [Alibaba Cluster Trace Program](https://github.com/alibaba/clusterdata) allows use for research and study. The MIT License of this repository does not apply to the trace.

## Helios

`helios/data.zip` is the unchanged archive that the authors of Helios distribute. It holds the jobs of four SenseTime clusters, named Venus, Uranus, Saturn and Earth. `scripts/03_train_helios.py` reads it directly, so it does not have to be unpacked. Unpacked it takes about 340 MB.

- Source: <https://github.com/S-Lab-System-Group/HeliosData>
- Paper: Hu et al., *Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters*, SC 2021, [doi:10.1145/3458817.3476223](https://doi.org/10.1145/3458817.3476223)
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The MIT License of this repository does not apply to the trace. The Helios files in `predictions/` contain job records derived from it. We selected the GPU jobs of four months, kept the last 20% of each month, removed jobs with more than 8 GPUs, renamed the columns and added predicted runtimes.
