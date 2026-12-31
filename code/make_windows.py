r"""Cut onset-anchored slabs from the converted EvEMTBench episodes (one slab per episode).

Each slab holds the line-end meters (8 on DoubleLine, 29 on CIGRE MV; I_A..C, V_A..C each) from one cycle + PRE_MAX
samples before onset to POST_MAX samples after it:
    slab sample ONSET = N + PRE_MAX is the first sample at or after the event onset.
The training script picks the actual window (and the window one cycle earlier for dI) from it,
so window length, pre-onset samples and trigger jitter can change without rebuilding.

Writes <out>\X.npy (n, 640, 48) float32, <out>\y.csv (labels), <out>\info.json.

Usage (from the repository root):
  python code\make_windows.py data\adapt_grid\npy\DoubleLine data\adapt_grid\onset\DoubleLine --family adapt_grid --repo repos\evemtbench-benchmark
  python code\make_windows.py data\benchmark\npy\DoubleLine data\benchmark\onset\DoubleLine --family benchmark --repo repos\evemtbench-benchmark
  (other grids: add --grid CigreMVGrid and use CigreMVGrid in both paths; all line-end meters are used)
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

FS, F0 = 9600, 50
N = FS // F0                 # 192 samples per cycle
PRE_MAX, POST_MAX = 64, 384  # margins kept around the onset
ONSET = N + PRE_MAX          # 256
SLAB = N + PRE_MAX + POST_MAX  # 640

PG = ["AG", "BG", "CG", "AB", "BC", "CA", "ABG", "BCG", "CAG", "ABC", "NF"]   # NF: switching event
FC = ["flt_1phg_shc", "flt_1phg_shc_w_arc", "flt_2ph_shc", "flt_2phg_shc", "flt_3ph_shc",
      "flt_1phg_incipient", "flt_1phg_incipient_w_arc"]                     # DoubleLine (7 classes)
FC_HIF = FC + ["flt_1phg_hif", "flt_1phg_hif_w_arc"]                         # grids with HIF (9 classes)
ELEM = ["MainLn1-2A", "MainLn1-2B", "MainLn2-3A", "MainLn2-3B", "MainBus1", "MainBus2", "MainBus3", "none"]
METERS = ["MainBus1_MainLn1-2A", "MainBus1_MainLn1-2B", "MainBus2_MainLn1-2A", "MainBus2_MainLn1-2B",
          "MainBus2_MainLn2-3A", "MainBus2_MainLn2-3B", "MainBus3_MainLn2-3A", "MainBus3_MainLn2-3B"]
Q = ["I_A", "I_B", "I_C", "V_A", "V_B", "V_C"]
SPLIT_DIR = {"DoubleLine": "double_line", "CigreMVGrid": "cigre_mv", "TestGrid110kV": "testgrid_110kv",
             "IEEE39BusSystem": "ieee39"}


def _num(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def grid_layout(grid, channels):
    """Meters (line ends, global view) and element classes for a grid. DoubleLine keeps the
    original fixed lists so its earlier results and checkpoints stay valid."""
    if grid == "DoubleLine":
        return METERS, ELEM, FC
    pts = list(dict.fromkeys(c.split(":")[0] for c in channels))
    meters = [m for m in pts if "_MainLn" in m]                       # every measured line end
    lines = sorted({m.split("_", 1)[1] for m in meters}, key=_num)
    buses = sorted({m.split("_", 1)[0] for m in pts}, key=_num)
    return meters, lines + buses + ["none"], FC_HIF


def pg_label(et, p1, p2):
    if not et.startswith("flt_"):
        return PG.index("NF")
    if et.startswith("flt_3ph"):
        return PG.index("ABC")
    if et.startswith("flt_1ph"):
        return PG.index(p1.strip().upper() + "G")
    two = p2.strip().upper().replace("BA", "AB").replace("CB", "BC").replace("AC", "CA")
    return PG.index(two + ("G" if et.startswith("flt_2phg") else ""))


def official_split(repo, family, grid):
    if not repo:
        return {}
    d = Path(repo) / "src" / "evemtbench" / "splits" / "v1.0" / "held_out" / SPLIT_DIR.get(grid, grid)
    out = {}
    for part in ("train", "val", "test", "benchmark"):
        f = d / f"{part}.txt"
        if f.exists():
            for line in f.read_text().split():
                fam, _, k = line.split(":")
                if fam == family:
                    out[int(k)] = part
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="converted folder with X.f32, X.json, meta.csv")
    ap.add_argument("out")
    ap.add_argument("--family", required=True, choices=["adapt_grid", "benchmark"])
    ap.add_argument("--grid", default="DoubleLine", choices=list(SPLIT_DIR))
    ap.add_argument("--repo", default=None, help="evemtbench-benchmark clone (official split column)")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.load(open(src / "X.json"))
    X = np.memmap(src / "X.f32", "float32", "r", shape=tuple(info["shape"]))
    meta = pd.read_csv(src / "meta.csv", low_memory=False)
    ch = info["channels"]
    meters, elem, fcl = grid_layout(a.grid, ch)
    cols = [ch.index(f"{m}:{q}") for m in meters for q in Q]
    print(f"{a.grid}: {len(meters)} line-end meters, {len(elem) - 1} fault elements, {len(fcl)} fault classes")

    et = meta["events/event_type"].astype(str).replace({"switch_inrushLV": "switch_inrush_lv",
                                                         "switch_inrushHV": "switch_inrush_hv"})
    t0 = meta["events/event_start"].astype(float).to_numpy()
    n0 = np.array([math.ceil((t - 1.0) * FS - 1e-6) for t in t0])
    ok = (n0 - ONSET >= 0) & (n0 - ONSET + SLAB <= X.shape[1])
    if not ok.all():
        print(f"dropping {int((~ok).sum())} episodes whose onset is too close to the record edge")

    rows = np.flatnonzero(ok)
    Y = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.float32, shape=(len(rows), SLAB, len(cols)))
    for j, r in enumerate(rows):
        Y[j] = X[r, n0[r] - ONSET:n0[r] - ONSET + SLAB][:, cols]
        if (j + 1) % 2000 == 0:
            print(f"  {j + 1}/{len(rows)}", flush=True)
    Y.flush()

    m = meta.iloc[rows].reset_index(drop=True)
    e = et.iloc[rows].reset_index(drop=True)
    is_f = e.str.startswith("flt_")
    tgt = m["events/event_target"].astype(str)
    shc = e.isin(fcl[:5])
    load_cols = [c for c in m.columns if c.startswith("loads/") and c.endswith("/load_p") and "Switch" not in c]
    y = pd.DataFrame({
        "sim_idx": m["general/sim_idx"].astype(int),
        "family": a.family,
        "event_type": e,
        "is_fault": is_f.astype(int),
        "pg": [pg_label(t, str(p1), str(p2)) for t, p1, p2 in
               zip(e, m["events/event_phase_select_1ph"], m["events/event_phase_select_2ph"])],
        "fc": [fcl.index(t) if t in fcl else -1 for t in e],
        "elem": [elem.index(g) if (f and g in elem) else elem.index("none") for f, g in zip(is_f, tgt)],
        "loc": np.where(is_f & tgt.str.startswith("MainLn"),
                        m["events/event_flt_target_line_location"].astype(float) / 100, np.nan),
        "rf": np.where(shc, m["events/event_flt_shc_resistance"].astype(float),
                       np.where(is_f, m["events/event_flt_hif_resistance"].astype(float), np.nan)),
        "grnd": m["grounding/grnd_type"].astype(str) if "grounding/grnd_type" in m else "fixed",
        "load_p": m[load_cols].astype(float).sum(axis=1) if load_cols else np.nan,   # total load (DoubleLine: Ld2)
        "onset_frac": (t0[rows] - 1.0) * FS - (n0[rows] - 1),   # position of onset inside the sample gap
    })
    bad = sorted(set(tgt[is_f]) - set(elem))
    if bad:
        print("WARNING: fault targets without an element class (labelled 'none'):", bad)
    sp = official_split(a.repo, a.family, a.grid)
    y["official"] = [sp.get(k, "") for k in y["sim_idx"]]
    y.to_csv(out / "y.csv", index=False)
    json.dump({"fs": FS, "f0": F0, "N": N, "pre_max": PRE_MAX, "post_max": POST_MAX, "onset": ONSET,
               "grid": a.grid, "meters": meters, "quantities": Q, "PG": PG, "FC": fcl, "ELEM": elem,
               "source": str(src)},
              open(out / "info.json", "w"), indent=1)

    print(f"\n{len(rows)} slabs of {SLAB} samples x {len(cols)} channels -> {out / 'X.npy'}")
    print(y["event_type"].value_counts().to_string())
    if sp:
        print("official split:", y["official"].value_counts().to_dict())
    print("pre-onset check (max |I| change over one cycle before onset / after, median):",
          f"{np.median(np.abs(Y[:200, N:ONSET, :] - Y[:200, :ONSET - N, :]).max((1, 2)) / (np.abs(Y[:200, ONSET:ONSET + N, :] - Y[:200, ONSET - N:ONSET, :]).max((1, 2)) + 1e-9)):.2e}")


if __name__ == "__main__":
    main()
