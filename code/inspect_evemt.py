r"""Read-only inspector for one extracted EvEMTBench grid folder (raw exports).

Usage (PowerShell):
  python inspect_evemt.py extracted\DoubleLine --repo evemtbench-benchmark `
         --grid double_line --family benchmark > evemt_info.txt

Prints: folder layout, label-file columns and value ranges, fault parameters,
one raw episode (header, shape, sampling, channels, pre/post-onset currents),
and whether the episode ids match the benchmark's committed splits.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FS, T0 = 9600.0, 1.0  # export rate, export start time (s)


def hr(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def read_header(p):
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        first = f.readline()
        sep = ";" if first.count(";") > first.count(",") else ","
        f.seek(0)
        r = csv.reader(f, delimiter=sep)
        return next(r), next(r), sep


def layout(root):
    hr("1. Layout (everything except data/result*.csv)")
    n_data, size = 0, 0
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.parent.name == "data" and p.name.startswith("result"):
            n_data += 1
            size += p.stat().st_size
            continue
        kind = "dir " if p.is_dir() else f"{p.stat().st_size/1e6:9.2f} MB"
        print(f"  {kind}  {p.relative_to(root)}")
    print(f"\n  data/result*.csv: {n_data} files, {size/1e9:.2f} GB, "
          f"avg {size/max(n_data,1)/1e6:.2f} MB")
    lab = [p for p in root.rglob("*.csv") if p.parent.name == "labels"]
    lab += [p for p in root.rglob("*settings*.csv") if p not in lab]
    names = {p.name for p in lab}
    if "settings_clean.csv" in names:
        print("  -> labels/settings_clean.csv found: dataset v0.1 layout (benchmark 1.x)")
    elif "labels.csv" in names:
        print("  -> labels/labels.csv found: dataset V1/v2 layout (NOT the 1.x results data)")
    return lab


def labels(lab):
    hr("2. Label file(s)")
    if not lab:
        print("  none found")
        return None
    for p in lab:
        print(f"  {p}")
    p = next((q for q in lab if q.name in ("settings_clean.csv", "labels.csv")), lab[0])
    _, _, sep = read_header(p)
    df = pd.read_csv(p, sep=sep, low_memory=False)
    print(f"\n  using {p.name}: {df.shape[0]} rows x {df.shape[1]} cols")
    print("\n  column | dtype | n_unique | examples")
    for c in df.columns:
        u = df[c].dropna().unique()
        ex = ", ".join(str(v)[:28] for v in u[:5])
        print(f"  {c} | {df[c].dtype} | {len(u)} | {ex}")
    return df


def col(df, *names):
    for n in names:
        if n in df.columns:
            return n
    return None


def faults(df):
    hr("3. Event and fault parameters")
    et = col(df, "events/event_type")
    if et is None:
        print("  no events/event_type column")
        return
    print(df[et].value_counts().to_string())
    st = col(df, "events/event_start")
    if st:
        s = df[st].astype(float)
        print(f"\n  event_start: min {s.min():.4f}  max {s.max():.4f}  unique {s.nunique()}")
    f = df[df[et].astype(str).str.startswith("flt_")]
    if f.empty:
        return
    for name in ("events/event_target", "events/event_flt_target"):
        if name in f.columns:
            print(f"\n  {name} (faults):\n" + f[name].value_counts().head(20).to_string())
    loc = col(f, "events/event_flt_target_line_location")
    if loc:
        v = f[loc].astype(float)
        print(f"\n  location %: unique {v.nunique()}  min {v.min():.2f}  max {v.max():.2f}"
              f"  values {np.unique(v.dropna().round(2))[:12]}")
    for rc in ("events/event_flt_shc_resistance", "events/event_flt_hif_resistance"):
        if rc in f.columns:
            g = f.groupby(et)[rc].agg(["min", "median", "max", "nunique"])
            print(f"\n  {rc} by type:\n" + g.to_string())
    dc = col(f, "events/event_iflt_duration")
    if dc:
        print(f"\n  incipient duration (s):\n" + f.groupby(et)[dc].describe().to_string())


def episode(root, df, n_show=2):
    hr("4. Raw episodes")
    files = sorted((root / "data").glob("result*.csv"),
                   key=lambda p: int(p.stem.replace("result", "") or -1))
    if not files:
        print("  no data/result*.csv")
        return []
    ids = [int(p.stem.replace("result", "")) for p in files]
    print(f"  sim_idx from file names: {len(ids)} files, min {min(ids)}, max {max(ids)}")
    pick = files[:n_show]
    et = col(df, "events/event_type") if df is not None else None
    sid = col(df, "general/sim_idx") if df is not None else None
    if et and sid:  # add one line-fault episode
        f = df[df[et].astype(str).str.contains("flt_1phg_shc|flt_3ph_shc", regex=True)]
        if len(f):
            p = root / "data" / f"result{int(f[sid].iloc[0])}.csv"
            if p.exists() and p not in pick:
                pick.append(p)
    for p in pick:
        top, sub, sep = read_header(p)
        x = pd.read_csv(p, sep=sep, header=None, skiprows=2).to_numpy(float)
        t = x[:, 0]
        print(f"\n  {p.name}: shape {x.shape}, sep '{sep}'")
        print(f"    time {t[0]:.6f} .. {t[-1]:.6f} s, dt median {np.median(np.diff(t))*1e6:.3f} us"
              f" ({1/np.median(np.diff(t)):.1f} Hz)")
        cubs = []
        for j in range(1, len(top), 6):
            cubs.append((top[j], sub[j:j + 6]))
        print(f"    {len(cubs)} groups of 6 channels; first group sub-labels: {cubs[0][1]}")
        row = None
        if df is not None and sid:
            k = int(p.stem.replace("result", ""))
            m = df[df[sid] == k]
            row = m.iloc[0] if len(m) else None
        if row is not None:
            info = {c: row[c] for c in ("events/event_type", "events/event_start",
                                        "events/event_target",
                                        "events/event_flt_target_line_location",
                                        "events/event_flt_shc_resistance") if c in row}
            print(f"    labels: {info}")
        n0 = None
        if row is not None and "events/event_start" in row:
            n0 = int(round((float(row["events/event_start"]) - T0) * FS))
        print("    cubicle | peak|I| pre (A) | peak|I| post 20ms (A) | peak|V| pre (kV)")
        for j, (name, s) in enumerate(cubs):
            c = 1 + 6 * j
            ii = [c + q for q in range(6) if "Isec" in s[q]]
            vv = [c + q for q in range(6) if "Usec" in s[q]]
            if n0 and 200 < n0 < len(t) - 200:
                pre = np.abs(x[n0 - 192:n0][:, ii]).max()
                post = np.abs(x[n0:n0 + 192][:, ii]).max()
                vp = np.abs(x[n0 - 192:n0][:, vv]).max() / 1e3
                print(f"    {name} | {pre:.1f} | {post:.1f} | {vp:.2f}")
            else:
                print(f"    {name} | peak|I| {np.abs(x[:, ii]).max():.1f} | "
                      f"peak|V| {np.abs(x[:, vv]).max()/1e3:.2f} kV")
    return ids


def splits(ids, df, repo, grid, family):
    hr("5. Match with committed splits")
    if not repo:
        print("  --repo not given; skipped")
        return
    d = Path(repo) / "src" / "evemtbench" / "splits" / "v1.0" / "held_out" / grid
    if not d.exists():
        print(f"  {d} not found")
        return
    want = set()
    for f in d.glob("*.txt"):
        for line in f.read_text().split():
            fam, _, k = line.split(":")
            if fam == family:
                want.add(int(k))
    have = set(ids)
    print(f"  split ids ({family}): {len(want)}   files: {len(have)}   "
          f"common: {len(want & have)}   only-split: {len(want - have)}   "
          f"only-files: {len(have - want)}")
    sid = col(df, "general/sim_idx") if df is not None else None
    if sid:
        lab = set(df[sid].astype(int))
        print(f"  label rows: {len(lab)}   common with split: {len(want & lab)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="extracted grid folder, e.g. ...\\extracted\\DoubleLine")
    ap.add_argument("--repo", default=None, help="path to evemtbench-benchmark clone")
    ap.add_argument("--grid", default="double_line")
    ap.add_argument("--family", default="benchmark", choices=["benchmark", "adapt_grid"])
    a = ap.parse_args()
    root = Path(a.root)
    if not (root / "data").exists():
        sub = [p for p in root.iterdir() if (p / "data").exists()]
        if sub:
            root = sub[0]
    print(f"root: {root}\npython {sys.version.split()[0]}, pandas {pd.__version__}")
    lab = layout(root)
    df = labels(lab)
    if df is not None:
        faults(df)
    ids = episode(root, df)
    splits(ids, df, a.repo, a.grid, a.family)


if __name__ == "__main__":
    main()
