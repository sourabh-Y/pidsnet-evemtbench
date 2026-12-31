r"""Collect all result files in runs\ into tables (mean +- std over seeds).

Usage (from D:\hallucinations\cnn-fault\evemtbench):
  python code\summarize.py runs > notes\summary.txt
  python code\summarize.py runs "no class weights" > notes\final.txt   (only configurations containing the text)
Also writes notes\summary.csv (one row per configuration, split, test set and noise level).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SHC = ["flt_1phg_shc", "flt_1phg_shc_w_arc", "flt_2ph_shc", "flt_2phg_shc", "flt_3ph_shc"]
INC = ["flt_1phg_incipient", "flt_1phg_incipient_w_arc", "flt_1phg_hif", "flt_1phg_hif_w_arc"]
COLS = [("shc_type", "SC type %"), ("shc_el", "SC element %"), ("shc_fl", "SC loc err %"),
        ("fc_bacc", "FC bal %"), ("inc_type", "HIF/Inc type %"), ("inc_el", "HIF/Inc element %"),
        ("nf_rec", "Switching rec %"), ("det_bacc", "Detect bal %"), ("inc_auc", "Inc-vs-switch AUC %")]


def pooled(r, types):
    """Weighted mean of by_type entries (for files written before the 'shc' key existed)."""
    bt = r.get("by_type", {})
    out = {}
    for k in ("pg", "el", "fc", "fl_mae"):
        num = den = 0.0
        for t in types:
            if t in bt and k in bt[t]:
                num += bt[t][k] * bt[t]["n"]
                den += bt[t]["n"]
        if den:
            out[k] = num / den
    return out


def metrics(r):
    s = r.get("shc") or pooled(r, SHC)
    i = r.get("incipient") or pooled(r, INC)
    pct = lambda v: None if v is None else 100 * v
    return {"shc_type": pct(s.get("pg")), "shc_el": pct(s.get("el")), "shc_fl": s.get("fl_mae"),
            "fc_bacc": pct(r.get("fc_bacc")), "inc_type": pct(i.get("pg")), "inc_el": pct(i.get("el")),
            "nf_rec": pct(r.get("nf_recall")), "det_bacc": pct(r.get("det_bacc")),
            "inc_auc": pct(r.get("det_auc_inc"))}


def config(a, tag):
    if "_base-" in tag:
        inp = a.get("input", "raw")
        reg = "" if a.get("regime", "evemt") == "evemt" else ", PIDS-Net training"
        if a.get("regime", "evemt") == "evemt" and a.get("cw", 1) == 0:
            reg += ", no class weights"
        if a["model"] == "pids1":
            return f"Single-stream PIDS-Net (ablation), benchmark training{reg} [all heads on {a['feat'].replace('_', '+')}]"
        if a["model"] == "pids":
            return f"PIDS-Net, benchmark training{reg} [type {a['feat'].replace('_', '+')}; loc {a['loc_feat'].replace('_', '+')}]"
        return f"{a['model'].upper()} ({'raw' if inp == 'raw' else 'PIDS front end'}{reg})"
    name = "PIDS-Net" if a.get("model", "pids") == "pids" else "single stream"
    extra = []
    if a.get("L", 192) != 192:
        extra.append(f"L{a['L']}")
    if a.get("jitter_tr"):
        extra.append(f"jitter{a['jitter_tr']}")
    return f"{name} [type {a['type_feat'].replace('_', '+')}; loc {a['loc_feat'].replace('_', '+')}" + \
        ("; " + " ".join(extra) if extra else "") + "]"


def main(d, only=None):
    recs = {}
    for f in sorted(Path(d).glob("*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        a, tag = r.get("args", {}), r.get("tag", f.stem)
        snr = a.get("snr_te", 30)
        jit = a.get("jitter_te", 0)
        for st in ("val", "test", "benchmark"):
            if st not in r or st == "val":
                continue
            key = (tag, snr, jit, st)
            m = metrics(r[st])
            # prefer files that carry the newer summary keys (re-scored versions)
            rank = ("shc" in r[st]) + ("det_auc_inc" in r[st])
            if key not in recs or rank > recs[key]["rank"]:
                recs[key] = {"cfg": config(a, tag), "grid": a.get("grid", "DoubleLine"),
                             "split": a.get("split"), "seed": a.get("seed"),
                             "snr": snr, "jitter": jit, "set": st, "rank": rank, **m}
    if not recs:
        sys.exit("no result files found")
    df = pd.DataFrame(recs.values())
    g = df.groupby(["grid", "cfg", "split", "set", "snr", "jitter"])
    rows = []
    for k, sub in g:
        row = dict(zip(["grid", "cfg", "split", "set", "snr", "jitter"], k), seeds=len(sub))
        for c, _ in COLS:
            v = sub[c].dropna().to_numpy(float)
            row[c] = v.mean() if len(v) else np.nan
            row[c + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        rows.append(row)
    S = pd.DataFrame(rows)
    if only:
        S = S[S.cfg.str.contains(only, regex=False)]
    out = Path("notes")
    out.mkdir(exist_ok=True)
    S.to_csv(out / "summary.csv", index=False)

    def fmt(row, c):
        v, sd = row[c], row[c + "_sd"]
        if np.isnan(v):
            return "-"
        return f"{v:.2f}" + (f"+-{sd:.2f}" if not np.isnan(sd) else "")

    def table(T, title):
        print(f"\n## {title}\n")
        print("| configuration | seeds | " + " | ".join(lab for _, lab in COLS) + " |")
        print("|---|---|" + "---|" * len(COLS))
        for _, row in T.sort_values("cfg").iterrows():
            print(f"| {row['cfg']} | {row['seeds']} | " + " | ".join(fmt(row, c) for c, _ in COLS) + " |")

    base = S[(S.snr == 30) & (S.jitter == 0)]
    for grid in sorted(S.grid.unique(), key=lambda g: (g != "DoubleLine", g)):
        for split in ("official", "rf", "load", "grnd"):
            for st in ("test", "benchmark"):
                T = base[(base.grid == grid) & (base.split == split) & (base.set == st)]
                if len(T):
                    table(T, f"{grid}: {split} split, {st} set (30 dB)")

    N = S[(S.split == "official") & S.cfg.str.startswith("PIDS-Net") & (S.jitter == 0)]
    for grid, cfg in sorted(set(zip(N.grid, N.cfg))):
        sub = N[(N.cfg == cfg) & (N.grid == grid)]
        if sub.snr.nunique() < 2:
            continue
        for st in ("test", "benchmark"):
            T = sub[sub.set == st].copy()
            T["order"] = T.snr.replace({0: 999})
            print(f"\n## Noise sweep ({grid}): {cfg}, official {st}\n")
            print("| test SNR | seeds | " + " | ".join(lab for _, lab in COLS) + " |")
            print("|---|---|" + "---|" * len(COLS))
            for _, row in T.sort_values("order").iterrows():
                snr = "none" if row.snr <= 0 else f"{row.snr:g} dB"
                print(f"| {snr} | {row['seeds']} | " + " | ".join(fmt(row, c) for c, _ in COLS) + " |")
    J = S[(S.split == "official") & (S.snr == 30)]
    for grid in sorted(J.grid.unique(), key=lambda g: (g != "DoubleLine", g)):
        Jg = J[J.grid == grid]
        cfgs = [c for c in sorted(Jg.cfg.unique()) if Jg[Jg.cfg == c].jitter.nunique() > 1]
        if not cfgs:
            continue
        for st in ("test", "benchmark"):
            print(f"\n## Trigger error ({grid}): official {st}, 30 dB (onset error drawn uniformly within +-the value)\n")
            print("| configuration | trigger error | seeds | " + " | ".join(lab for _, lab in COLS) + " |")
            print("|---|---|---|" + "---|" * len(COLS))
            for c in cfgs:
                T = Jg[(Jg.cfg == c) & (Jg.set == st)].sort_values("jitter")
                for _, row in T.iterrows():
                    j = int(row.jitter)
                    jt = "0" if j == 0 else f"+-{j / 9.6:.1f} ms ({j} samples)"
                    print(f"| {c} | {jt} | {row['seeds']} | " + " | ".join(fmt(row, k) for k, _ in COLS) + " |")
    print(f"\n(saved {out / 'summary.csv'}; SC = short circuits, HIF/Inc = high-impedance and incipient faults)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs", sys.argv[2] if len(sys.argv) > 2 else None)
