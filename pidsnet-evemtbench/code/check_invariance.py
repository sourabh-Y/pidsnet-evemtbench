r"""Physics check on EvEMTBench benchmark-DoubleLine: does the normalized incremental-current
pattern stay the same when only the fault resistance changes (Proposition 1)?

The benchmark family is a sweep: every (fault type, faulted element, location, phase) is
simulated at R_f = 1, 10 and 40 ohm, all with onset at 1.1 s. For each episode we take the
first cycle after onset at the 8 line meters, form I and dI = i(n) - i(n - one cycle),
apply Clarke per meter, and reduce each of the 24 channels to its RMS. The 24-value pattern
is divided by its maximum (as in PIDS-Net), so fault size drops out.

Prints, per fault type:
  1. pre-onset check: RMS of dI before onset relative to after (should be ~0)
  2. pattern distance (mean |difference|) between R_f values of the same case, compared
     with the distance between neighbouring locations / other elements at the same R_f
  3. zero-training nearest-neighbour test: templates from R_f = 1 ohm, queries at 10 and
     40 ohm; accuracy of faulted element (7 classes) and location (5 values), I vs dI

Usage (from the repository root):
  python code\check_invariance.py data\benchmark\npy\DoubleLine > notes\invariance.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FS, F0 = 9600, 50
N = FS // F0                     # 192 samples per cycle
CLARKE = np.array([[2 / 3, -1 / 3, -1 / 3], [0, 1 / np.sqrt(3), -1 / np.sqrt(3)], [1 / 3, 1 / 3, 1 / 3]])
TYPES = ["flt_1phg_shc", "flt_2ph_shc", "flt_2phg_shc", "flt_3ph_shc", "flt_1phg_shc_w_arc"]


def load(d):
    d = Path(d)
    info = json.load(open(d / "X.json"))
    X = np.memmap(d / "X.f32", "float32", "r", shape=tuple(info["shape"]))
    meta = pd.read_csv(d / "meta.csv", low_memory=False)
    return X, meta, info["channels"]


def main(d):
    X, meta, ch = load(d)
    meters = sorted({c.split(":")[0] for c in ch if "_MainLn" in c})
    idx = np.array([[ch.index(f"{m}:I_{p}") for p in "ABC"] for m in meters])   # (8, 3)
    print(f"line meters ({len(meters)}): {meters}")

    et = meta["events/event_type"].astype(str)
    rows = np.flatnonzero(et.isin(TYPES).to_numpy())
    n0 = np.round((meta["events/event_start"].to_numpy() - 1.0) * FS).astype(int)

    pats = {"I": [], "dI": []}
    pre_ratio = []
    for r in rows:
        k = n0[r]
        x = np.asarray(X[r, k - 2 * N:k + N][:, idx.ravel()], dtype=np.float64)  # 3 cycles, 24 phase ch
        x = x.reshape(len(x), len(meters), 3) @ CLARKE.T                           # Clarke per meter
        cur = x[2 * N:]                                                            # first cycle after onset
        dI = x[2 * N:] - x[N:2 * N]
        dI_pre = x[N:2 * N] - x[:N]                                                # cycle before onset
        pre_ratio.append(np.sqrt((dI_pre ** 2).mean()) / max(np.sqrt((dI ** 2).mean()), 1e-9))
        for g, v in (("I", cur), ("dI", dI)):
            p = np.sqrt((v ** 2).mean(0)).ravel()                                  # 24 RMS values
            pats[g].append(p / p.max())
    pats = {g: np.array(v) for g, v in pats.items()}
    m = meta.iloc[rows].reset_index(drop=True)
    m["rf"] = m["events/event_flt_shc_resistance"].astype(float)
    m["loc"] = m["events/event_flt_target_line_location"].fillna(-1).astype(float)
    m["phase"] = m["events/event_phase_select_1ph"].astype(str).where(
        m["events/event_type"].str.startswith("flt_1ph"), m["events/event_phase_select_2ph"].astype(str))
    m.loc[m["events/event_type"] == "flt_3ph_shc", "phase"] = "abc"
    m["elem"] = m["events/event_target"].astype(str)
    m["pre"] = pre_ratio

    print("\n1. dI before onset / dI after onset (RMS ratio; ~0 means a periodic pre-fault state)")
    print(m.groupby("events/event_type")["pre"].describe()[["mean", "max"]].to_string())

    print("\n2. Pattern distance (mean |difference| of the 24 normalized RMS values)")
    print("   same case, other R_f  vs  same R_f, neighbouring location  vs  same R_f, other element")
    out = []
    for t in TYPES:
        mt = m[m["events/event_type"] == t]
        if mt.empty:
            continue
        for g in ("I", "dI"):
            P = pats[g]
            d_rf, d_loc, d_el = [], [], []
            for _, grp in mt.groupby(["elem", "loc", "phase"]):
                ii = grp.index.to_numpy()
                for a in range(len(ii)):
                    for b in range(a + 1, len(ii)):
                        d_rf.append(np.abs(P[ii[a]] - P[ii[b]]).mean())
            for (el, ph, rf), grp in mt.groupby(["elem", "phase", "rf"]):
                g2 = grp.sort_values("loc")
                ii = g2.index.to_numpy()
                d_loc += [np.abs(P[ii[j]] - P[ii[j + 1]]).mean() for j in range(len(ii) - 1)]
            for (ph, rf, lc), grp in mt.groupby(["phase", "rf", "loc"]):
                ii = grp.index.to_numpy()
                d_el += [np.abs(P[ii[a]] - P[ii[b]]).mean() for a in range(len(ii)) for b in range(a + 1, len(ii))]
            out.append((t, g, np.mean(d_rf), np.mean(d_loc) if d_loc else np.nan, np.mean(d_el) if d_el else np.nan))
    print(pd.DataFrame(out, columns=["type", "input", "other R_f", "next location", "other element"])
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n3. Nearest neighbour, templates at R_f = 1 ohm, no training")
    res = []
    for t in TYPES:
        mt = m[m["events/event_type"] == t]
        tmpl = mt[mt["rf"] == 1.0]
        for q_rf in (10.0, 40.0):
            q = mt[mt["rf"] == q_rf]
            if q.empty or tmpl.empty:
                continue
            for g in ("I", "dI"):
                P = pats[g]
                ok_e, ok_l, n_l = 0, 0, 0
                for qi, row in q.iterrows():
                    cand = tmpl[tmpl["phase"] == row["phase"]]          # phase known (type stream's job)
                    dist = np.abs(P[cand.index.to_numpy()] - P[qi]).mean(1)
                    best = cand.iloc[int(np.argmin(dist))]
                    ok_e += best["elem"] == row["elem"]
                    if row["loc"] >= 0:
                        n_l += 1
                        ok_l += (best["elem"] == row["elem"]) and (best["loc"] == row["loc"])
                res.append((t, f"1 -> {q_rf:g}", g, 100 * ok_e / len(q), 100 * ok_l / max(n_l, 1)))
    print(pd.DataFrame(res, columns=["type", "R_f (ohm)", "input", "element acc %", "element+location acc %"])
          .to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"data\benchmark\npy\DoubleLine")
