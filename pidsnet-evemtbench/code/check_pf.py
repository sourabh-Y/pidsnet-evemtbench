"""Physics check (no training, no GPU): why high-resistance multi-phase faults can look like switching.

For each short circuit and switching event it takes the meter with the largest current change and computes,
from one-cycle 50 Hz phasors just before and just after onset:
  pf    = |P| / |S| of the incremental power  dS = sum over phases  V_pre * conj(I_post - I_pre)
  step  = |dI| / |I_pre|  (size of the current change relative to the pre-event current)
and prints medians by fault kind and R_f band, and by switching type.

  python code\\check_pf.py --grid CigreMVGrid > notes\\pf.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KIND = {0: "1ph-g", 1: "1ph-g", 2: "1ph-g", 3: "2ph", 4: "2ph", 5: "2ph",
        6: "2ph-g", 7: "2ph-g", 8: "2ph-g", 9: "3ph"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--family", default="adapt_grid")
    p.add_argument("--grid", default="CigreMVGrid")
    a = p.parse_args()
    d = Path(a.data) / a.family / "onset" / a.grid
    X = np.load(d / "X.npy", mmap_mode="r")
    y = pd.read_csv(d / "y.csv")
    info = json.load(open(d / "info.json"))
    N, O, nm = info["N"], info["onset"], len(info["meters"])
    shc = y.event_type.str.contains("_shc")
    sw = y.pg == 10
    rows = np.flatnonzero((shc | sw).to_numpy())
    k = np.exp(-2j * np.pi * np.arange(N) / N) * 2 / N
    pf, step = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for i in range(0, len(rows), 256):
        r = rows[i:i + 256]
        seg = np.asarray(X[r, O - N:O + N, :], dtype=np.float64).reshape(len(r), 2 * N, nm, 6)
        pre = np.einsum("ntmc,t->nmc", seg[:, :N], k)
        post = np.einsum("ntmc,t->nmc", seg[:, N:], k)
        dI = post[..., :3] - pre[..., :3]
        dS = (pre[..., 3:] * np.conj(dI)).sum(-1) / 2
        mag = np.abs(dI).sum(-1)
        j = mag.argmax(1)
        s = dS[np.arange(len(r)), j]
        pf[r] = np.abs(s.real) / (np.abs(s) + 1e-12)
        step[r] = mag[np.arange(len(r)), j] / (np.abs(pre[np.arange(len(r)), j, :3]).sum(-1) + 1e-12)
    y["pf"], y["step"] = pf, step

    f = y[shc].copy()
    f["kind"] = f.pg.map(KIND)
    f["R_f band"] = pd.cut(f.rf, [-0.01, 5, 20, 35, 50.01], labels=["0-5", "5-20", "20-35", "35-50"])
    q = lambda v: f"{np.nanmedian(v):.2f} [{np.nanpercentile(v, 25):.2f}-{np.nanpercentile(v, 75):.2f}]"
    print(f"{a.grid} {a.family}: median [25-75 %] at the meter with the largest current change\n")
    print("Short circuits (rf split trains on R_f <= 20, tests on > 35 ohm)")
    print(f.groupby(["kind", "R_f band"], observed=True).agg(n=("pf", "size"), pf=("pf", q), step=("step", q)).to_string())
    print("\nSwitching events")
    s = y[sw]
    print(s.groupby("event_type").agg(n=("pf", "size"), pf=("pf", q), step=("step", q)).to_string())


if __name__ == "__main__":
    main()
