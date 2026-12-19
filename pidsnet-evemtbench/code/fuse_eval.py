"""Type/location consistency rule, scored from the saved predictions (no GPU).

Rule: an event is a fault if the type head says fault OR the location head names an element (not "none").
When only the location head fires, the fault type is the type head's best fault class (pg_hat2).

  python code\\fuse_eval.py runs nocw > notes\\fuse.txt

Columns show "type head alone -> with the rule", mean over seeds. SC type with the rule needs pg_hat2
(run repred_all.py first); without it only the detection columns are filled.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import config  # noqa: E402

NF = 10
SEEDS = ("_s0", "_s1", "_s2", "_s3", "_s4")


def score(t, none):
    sw = (t.pg == NF).to_numpy()
    shc = t.event_type.str.contains("_shc").to_numpy()
    inc = ~sw & ~shc
    ft = (t.pg_hat != NF).to_numpy()
    fu = ft | (t.el_hat != none).to_numpy()
    r = {}
    for nm, f in (("", ft), ("_f", fu)):
        r["sc_det" + nm] = f[shc].mean() if shc.any() else np.nan
        r["inc_det" + nm] = f[inc].mean() if inc.any() else np.nan
        r["sw_fa" + nm] = f[sw].mean() if sw.any() else np.nan
        r["det_bacc" + nm] = (f[~sw].mean() + 1 - f[sw].mean()) / 2 if sw.any() and (~sw).any() else np.nan
    pg = t.pg.to_numpy()
    r["sc_type"] = (t.pg_hat.to_numpy()[shc] == pg[shc]).mean() if shc.any() else np.nan
    if "pg_hat2" in t:
        pf = np.where(ft, t.pg_hat, np.where(fu, t.pg_hat2, NF))
        r["sc_type_f"] = (pf[shc] == pg[shc]).mean() if shc.any() else np.nan
    else:
        r["sc_type_f"] = np.nan
    return r


def main(d="runs", only="nocw"):
    groups = defaultdict(list)
    for f in sorted(Path(d).glob("*_pred.csv")):
        tag = f.name[:-len("_pred.csv")]
        if "_eval_" in tag or (only and only not in tag):
            continue
        js = f.parent / f"{tag}.json"
        if not js.exists():
            continue
        args = json.load(open(js))["args"]
        p = pd.read_csv(f)
        none = int(p.loc[p.pg == NF, "elem"].iloc[0]) if (p.pg == NF).any() else int(p.elem.max())
        cfg = config(args, tag)
        for s in ("test", "benchmark"):
            t = p[p.set == s]
            if len(t):
                groups[(args.get("grid", "DoubleLine"), args["split"], s, cfg)].append(score(t, none))
    if not groups:
        print("no prediction files matched")
        return
    pct = lambda v: "-" if np.isnan(v) else f"{100 * v:.1f}"
    last = None
    for (grid, split, s, cfg) in sorted(groups):
        if (grid, split, s) != last:
            last = (grid, split, s)
            print(f"\n## {grid}: {split} split, {s} set (type head alone -> with the consistency rule)\n")
            print("| configuration | seeds | SC detected % | SC type % | HIF/Inc detected % | Switching false alarm % | Detect bal % |")
            print("|---|---|---|---|---|---|---|")
        rs = groups[(grid, split, s, cfg)]
        m = {k: np.nanmean([r[k] for r in rs]) if any(not np.isnan(r[k]) for r in rs) else np.nan for k in rs[0]}
        cells = [f"{pct(m[k])} -> {pct(m[k + '_f'])}" for k in ("sc_det", "sc_type", "inc_det", "sw_fa", "det_bacc")]
        print(f"| {cfg} | {len(rs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs", sys.argv[2] if len(sys.argv) > 2 else "nocw")
