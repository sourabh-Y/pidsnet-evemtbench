# PIDS-Net on EvEMTBench

Code for the paper **"PIDS-Net: Physics-Informed Dual-Stream Learning for Sub-Cycle Fault Diagnosis
Under Operating-Condition Shift"** (submitted to *IEEE Transactions on Smart Grid*).

PIDS-Net identifies the fault type, the faulted element and the fault location from the line-end
meters of a grid **16.7 ms after fault onset**. A front end without trainable parameters forms
incremental currents and voltages, applies the Clarke transform and normalizes each group by its
peak; a **type stream** reads currents, voltages and their increments, and a **location stream**
reads only the normalized incremental currents, whose pattern does not depend on the fault
resistance (Proposition 1 in the paper). A consistency check declares a fault when either stream
says so.

Everything is evaluated on the public **EvEMTBench** benchmark (DoubleLine 110 kV and CIGRÉ MV
20 kV grids) with the official partition and three shift partitions (fault resistance, load,
grounding), against the benchmark's five reference networks (with and without our front end) and
its impedance-based fault locator.

| Short-circuit location error (%), 30 dB | DoubleLine official | DoubleLine R_f shift | CIGRÉ MV official | CIGRÉ MV R_f shift |
|---|---|---|---|---|
| Best reference network | 1.92 | 3.10 | 12.33 | 16.73 |
| Two-ended impedance locator, true line given, 16.7 ms | 1.81 | 2.65 | 17.27 | 21.81 |
| **PIDS-Net** (line not given, 16.7 ms) | **1.56** | **2.02** | **11.79** | **15.31** |

See the paper for where the impedance locator is more accurate (clean data, exact line
parameters, 40 ms of data) and for all other metrics.

## Repository layout

```
code/      all scripts (see the table below)
scripts/   reproduce.ps1: every command, in order
paper/     fig_framework.tex (TikZ source of Fig. 1)
```

Local folders created when you run the pipeline (ignored by git): `archives/` (downloads),
`repos/` (benchmark clone), `data/` (converted data, ~90 GB), `runs/` (results and models),
`notes/` (text outputs). Keep at least 150 GB free.

## Setup

```powershell
conda create -n pidsnet python=3.12 -y
conda activate pidsnet
# install PyTorch for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

## Data

1. Download from the EvEMTBench dataset, version 0.1 (https://doi.org/10.48742/fau.abpd-r521,
   CC BY 4.0), into `archives/`:
   `benchmark-DoubleLine.tar.gz`, `adapt_grid-DoubleLine.tar.gz`,
   `benchmark-CigreMVGrid.tar.gz`, `adapt_grid-CigreMVGrid.tar.gz`.
2. Clone the benchmark code (for the official partition):
   ```powershell
   git clone https://github.com/EvEMTBench/evemtbench-benchmark repos/evemtbench-benchmark
   ```

## Reproducing the paper

Run the sections of `scripts/reproduce.ps1` from the repository root. The training sections take
roughly a day on two V100 GPUs with several jobs in parallel (each job needs 2–7 GB of GPU memory);
everything else runs on a CPU.

| Script | What it does | Paper |
|---|---|---|
| `convert_evemt.py` | streams a dataset archive into one float32 array + labels | Sec. III |
| `make_windows.py` | onset-anchored windows (3.3 ms before to 16.7 ms after onset, plus one cycle) and labels | Sec. III-B |
| `check_invariance.py` | checks Proposition 1 on the benchmark sweep, no training | Sec. IV-A |
| `train_base.py` | trains/evaluates PIDS-Net (`--model pids`), the one-stream ablation (`pids1`) and the reference networks (`cnn resnet tst gru mlp`, `--input raw` or `pids`) | Sec. VI |
| `train_pids.py` | front end, PIDS-Net streams, data splits and metrics (used by `train_base.py`) | Sec. IV |
| `summarize.py` | collects all runs into tables (mean ± std over seeds), incl. the noise sweep | Tables I–IV, Fig. 2 |
| `repred_all.py`, `fuse_eval.py` | type/location consistency check | Table V |
| `check_pf.py` | power factor of the incremental power (why high-resistance faults look like switching) | Sec. VI-D |
| `impedance_fl.py` | one- and two-ended impedance locator on the same events, noise sweep, line-parameter error, PIDS-Net + impedance | Table VI, Fig. 2 |
| `cost_table.py` | parameters, multiply-accumulates and CPU time per decision | Table VII |
| `make_tables.py`, `plot_noise.py` | LaTeX tables and Fig. 2 from the text outputs | all tables, Fig. 2 |
| `inspect_evemt.py` | optional: inspects an extracted dataset folder | – |

Seeds: PIDS-Net and the front-end CNN/ResNet/TST use seeds 0–2; the other reference networks use
seed 0. All models use the same recipe (AdamW, lr 1e-3, weight decay 1e-4, cosine schedule,
60 epochs, batch 256, early stopping, no class weights) and the same noise (20–40 dB in training,
30 dB at test).

## Citation

If you use this code, please cite the paper (details will be added on publication) and EvEMTBench:

```bibtex
@article{oelhaf2026evemtbench,
  author  = {Oelhaf, Julian and Kordowich, Georg and Bergler, Christian and Maier, Andreas and J{\"a}ger, Johann and Bayer, Siming},
  title   = {{EvEMTBench}: An Open Benchmark for Machine Learning in Power System Protection},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-83698-7}
}
```

## License

MIT (see `LICENSE`). Parts of `code/train_base.py` and `code/impedance_fl.py` are adapted from
EvEMTBench (MIT); see `THIRD_PARTY_NOTICES.md`. The dataset is not included and is licensed
separately (CC BY 4.0).
