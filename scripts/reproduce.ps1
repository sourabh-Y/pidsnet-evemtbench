# Reproduces every number, table and figure of the paper (Windows PowerShell).
# Run from the repository root. Each section can be run on its own; training sections take hours.
# Before you start: put the four EvEMTBench archives in archives\ and clone the benchmark repo
# into repos\ (see README, "Data").

$ErrorActionPreference = "Stop"
$gpu = 0                     # GPU index; -1 = CPU
New-Item -ItemType Directory -Force notes, runs | Out-Null

# ---------------------------------------------------------------- 1. convert the raw archives (CPU)
python code\convert_evemt.py archives\benchmark-DoubleLine.tar.gz   data\benchmark\npy\DoubleLine
python code\convert_evemt.py archives\adapt_grid-DoubleLine.tar.gz  data\adapt_grid\npy\DoubleLine
python code\convert_evemt.py archives\benchmark-CigreMVGrid.tar.gz  data\benchmark\npy\CigreMVGrid
python code\convert_evemt.py archives\adapt_grid-CigreMVGrid.tar.gz data\adapt_grid\npy\CigreMVGrid

# ---------------------------------------------------------------- 2. onset-anchored windows (CPU)
foreach ($g in "DoubleLine", "CigreMVGrid") {
  foreach ($f in "adapt_grid", "benchmark") {
    python code\make_windows.py data\$f\npy\$g data\$f\onset\$g --family $f --grid $g --repo repos\evemtbench-benchmark
  }
}

# ---------------------------------------------------------------- 3. Proposition 1 check, no training (CPU)
python code\check_invariance.py data\benchmark\npy\DoubleLine > notes\invariance.txt

# ---------------------------------------------------------------- 4. main runs (GPU)
$splits = "official", "rf", "load", "grnd"
foreach ($g in "DoubleLine", "CigreMVGrid") {
  foreach ($sp in $splits) {
    foreach ($s in 0, 1, 2) {
      python code\train_base.py --grid $g --model pids --cw 0 --split $sp --seed $s --gpu $gpu              # PIDS-Net
      foreach ($m in "cnn", "resnet", "tst") {
        python code\train_base.py --grid $g --model $m --input pids --cw 0 --split $sp --seed $s --gpu $gpu  # front end, 3 seeds
      }
    }
    foreach ($m in "cnn", "resnet", "tst", "gru", "mlp") {
      python code\train_base.py --grid $g --model $m --input raw --cw 0 --split $sp --seed 0 --gpu $gpu      # raw input, 1 seed
    }
    foreach ($m in "gru", "mlp") {
      python code\train_base.py --grid $g --model $m --input pids --cw 0 --split $sp --seed 0 --gpu $gpu     # front end, 1 seed
    }
  }
}

# ---------------------------------------------------------------- 5. ablation (GPU)
foreach ($g in "DoubleLine", "CigreMVGrid") {
  foreach ($sp in "official", "rf") {
    foreach ($s in 0, 1, 2) {
      python code\train_base.py --grid $g --model pids1 --cw 0 --split $sp --seed $s --gpu $gpu               # one stream, same size
      python code\train_base.py --grid $g --model pids --loc_feat I --cw 0 --split $sp --seed $s --gpu $gpu   # location stream on I
    }
  }
}

# ---------------------------------------------------------------- 6. noise sweep, saved models only (GPU or CPU)
foreach ($g in "DoubleLine", "CigreMVGrid") {
  foreach ($snr in 20, 40, 50, 60, 0) {
    foreach ($s in 0, 1, 2) {
      python code\train_base.py --grid $g --model pids --cw 0 --split official --seed $s --eval_only --snr_te $snr --gpu $gpu
    }
  }
}

# ---------------------------------------------------------------- 7. analysis (CPU unless noted)
python code\repred_all.py runs nocw --gpu $gpu                               # adds columns the consistency check needs
python code\summarize.py runs "no class weights" > notes\final.txt           # Tables I-IV, noise sweep
python code\fuse_eval.py runs nocw > notes\fuse.txt                          # Table V (consistency check)
python code\check_pf.py --grid CigreMVGrid > notes\pf.txt                    # incremental power factor
python code\impedance_fl.py --grid DoubleLine > notes\impedance_DoubleLine.txt     # Table VI
python code\impedance_fl.py --grid CigreMVGrid > notes\impedance_CigreMVGrid.txt
python code\cost_table.py > notes\cost.txt                                   # Table VII
python code\make_tables.py notes > notes\tables.tex                          # all LaTeX tables
python code\plot_noise.py notes notes\fig_noise_impedance.pdf                # Fig. 2
