r"""Convert one EvEMTBench raw archive (or extracted folder) to a float32 array.

Reads the .tar.gz directly (no need to unpack the CSVs) and writes:
  <out>\X.f32         raw float32, shape (n_episodes, 4801, n_channels), C order
  <out>\X.json        shape, dtype, fs, t0, channel names
  <out>\index.csv     row -> sim_idx (row order of X)
  <out>\meta.csv      settings_clean.csv rows joined on sim_idx, in X row order
  <out>\aux\...       small non-data files (labels, graph pickle, settings)
  <out>\skipped.csv   files that failed checks (if any)

Load later with:
  info = json.load(open("X.json")); X = np.memmap("X.f32", "float32", "r", shape=tuple(info["shape"]))

Usage (PowerShell, from the repository root):
  python code\convert_evemt.py archives\benchmark-DoubleLine.tar.gz data\benchmark\npy\DoubleLine
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

FS, T0, NS = 9600.0, 1.0, 4801
_RES = re.compile(r"result(\d+)\.csv$")


def chan_names(top, sub):
    names, last = [], ""
    for t, s in zip(top[1:], sub[1:]):
        t = t or last  # blank top label -> same element as the column before
        last = t
        t = re.sub(r"^.*\\pex_", "", t.strip())          # Cub_2\pex_MainBus1_MainLn1-2A -> MainBus1_MainLn1-2A
        m = re.match(r"c:(Isec|Usec):([ABC])", s.strip())
        q = ("I" if m.group(1) == "Isec" else "V") + "_" + m.group(2) if m else s.strip()
        names.append(f"{t}:{q}")
    return names


def parse(item):
    """(sim_idx, bytes) -> (sim_idx, names, array float32 (NS, C)) or (sim_idx, None, error)."""
    k, b = item
    try:
        txt = b.decode("utf-8", errors="replace")
        l1, l2, _ = txt.split("\n", 2)
        sep = ";" if l1.count(";") > l1.count(",") else ","
        top = [c.strip().strip('"') for c in l1.rstrip("\r").split(sep)]
        sub = [c.strip().strip('"') for c in l2.rstrip("\r").split(sep)]
        x = pd.read_csv(io.BytesIO(b), sep=sep, header=None, skiprows=2,
                        dtype=np.float64, engine="c").to_numpy()
        if x.shape[0] != NS:
            return k, None, f"rows {x.shape[0]} != {NS}"
        t = x[:, 0]
        if abs(t[0] - T0) > 1e-6 or abs(np.median(np.diff(t)) * FS - 1) > 1e-3:
            return k, None, f"time axis t0={t[0]} dt={np.median(np.diff(t))}"
        if not np.isfinite(x).all():
            return k, None, "non-finite values"
        return k, chan_names(top, sub), x[:, 1:].astype(np.float32)
    except Exception as e:  # keep going, log it
        return k, None, repr(e)


def iter_tar(path, aux_dir):
    with tarfile.open(path, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name.replace("\\", "/")
            mm = _RES.search(name)
            f = tf.extractfile(m)
            if mm and "/data/" in "/" + name:
                yield int(mm.group(1)), f.read()
            elif m.size < 50e6:  # small aux file: keep basename only
                (aux_dir / Path(name).name).write_bytes(f.read())


def iter_dir(root, aux_dir):
    root = Path(root)
    if not (root / "data").exists():
        root = next(p for p in root.iterdir() if (p / "data").exists())
    for p in list((root / "labels").glob("*")) + list((root / "graphs").glob("*")):
        if p.is_file():
            (aux_dir / p.name).write_bytes(p.read_bytes())
    files = sorted((root / "data").glob("result*.csv"), key=lambda p: int(_RES.search(p.name).group(1)))
    for p in files:
        yield int(_RES.search(p.name).group(1)), p.read_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="archive .tar.gz or extracted grid folder")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="stop after N episodes (test run)")
    a = ap.parse_args()

    out = Path(a.out)
    aux = out / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    if (out / "X.json").exists():
        sys.exit(f"{out} already has X.json; delete the folder to redo")
    src = Path(a.src)
    it = iter_tar(src, aux) if src.is_file() else iter_dir(src, aux)
    if a.limit:
        it = (x for i, x in zip(range(a.limit), it))
    sem = threading.BoundedSemaphore(4 * a.workers)  # keeps at most this many CSVs in memory

    def bounded(gen):
        for item in gen:
            sem.acquire()
            yield item

    ref, rows, skipped = None, [], []
    t_start = time.time()
    with open(out / "X.f32.part", "wb") as fx, Pool(a.workers) as pool:
        for k, names, x in pool.imap(parse, bounded(it), chunksize=1):
            sem.release()
            if names is None:
                skipped.append((k, x))
                continue
            if ref is None:
                ref = names
            elif names != ref:
                if sorted(names) != sorted(ref):
                    skipped.append((k, "channel set differs"))
                    continue
                x = x[:, [names.index(n) for n in ref]]  # same channels, other order
            fx.write(np.ascontiguousarray(x).tobytes())
            rows.append(k)
            if len(rows) % 200 == 0:
                print(f"  {len(rows)} episodes, {time.time()-t_start:.0f} s", flush=True)

    if not rows:
        sys.exit(f"no episodes written; skipped: {skipped[:5]}")
    os.replace(out / "X.f32.part", out / "X.f32")
    info = {"shape": [len(rows), NS, len(ref)], "dtype": "float32", "fs": FS, "t0": T0,
            "channels": ref, "source": str(src)}
    json.dump(info, open(out / "X.json", "w"), indent=1)
    idx = pd.DataFrame({"row": range(len(rows)), "sim_idx": rows})
    idx.to_csv(out / "index.csv", index=False)
    if skipped:
        pd.DataFrame(skipped, columns=["sim_idx", "reason"]).to_csv(out / "skipped.csv", index=False)

    lab = aux / "settings_clean.csv"
    if lab.exists():
        s = pd.read_csv(lab, low_memory=False)
        s = s.loc[:, [c for c in s.columns if not c.startswith("Unnamed")]]
        meta = idx.merge(s, left_on="sim_idx", right_on="general/sim_idx", how="left")
        meta.to_csv(out / "meta.csv", index=False)
        miss = int(meta["general/sim_idx"].isna().sum())
    else:
        miss = -1

    gb = os.path.getsize(out / "X.f32") / 1e9
    print(f"\ndone: {len(rows)} episodes x {NS} samples x {len(ref)} channels = {gb:.2f} GB "
          f"in {time.time()-t_start:.0f} s")
    print(f"skipped: {len(skipped)}   episodes without a label row: {miss}")
    print("first channels:", ref[:6])
    lines = sorted({n.split(':')[0] for n in ref})
    print(f"{len(lines)} measurement points:", lines)


if __name__ == "__main__":
    main()
