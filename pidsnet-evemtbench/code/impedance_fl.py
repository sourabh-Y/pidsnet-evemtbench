"""Conventional impedance-based fault locator on the same test short circuits as the learned models (CPU only).

Methods follow EvEMTBench's reference locator (src/evemtbench/baselines/impedance.py, MIT licence):
  two-terminal  positive-sequence method with synchronised phasors from BOTH ends of the line
                (m = (Vs - Vr + ZL*Ir) / (ZL*(Is + Ir)), both currents into the line); independent of R_f
  one-terminal  reactance method at the lower-numbered end (overcurrent phase selector, k0 compensation)
One-ended lines (CIGRE MV 8-14) use the one-terminal method from the measured end.

Phasor windows (full-cycle DFT unless noted), counted from the event onset:
  decision  the cycle that ends where the learned models' window ends (+16.7 ms; holds 3.3 ms of pre-event data)
  half      half-cycle DFT ending at +16.7 ms (all post-onset; what a fast relay filter would use)
  cycle1    the first full cycle after onset (ends at +20 ms)
  cycle2    the second full cycle after onset (ends at +40 ms; closest to steady state)
Noise: per-channel power over the learned models' input region, as in their test noise.

Tables
  A  both methods, all windows, 30 dB and no noise; the true faulted line is GIVEN (oracle)
  B  two-terminal error against test SNR (oracle line)
  C  two-terminal error when the line impedance used is off by -10..+10 % (oracle line, 30 dB)
  D  no oracle: PIDS-Net's predicted element picks the line, the two-terminal method refines the location
     (if PIDS-Net names a bus or "none", its own location estimate is kept); needs the PIDS-Net
     prediction files in --runs (final recipe, any of seeds 0-2)
  E  error by fault kind on the R_f split (oracle line, 30 dB)

  python code\\impedance_fl.py --grid DoubleLine > notes\\impedance_DoubleLine.txt
  python code\\impedance_fl.py --grid CigreMVGrid > notes\\impedance_CigreMVGrid.txt

Errors are in % of line length (estimates clipped to [0, 100], NaN -> 50) on short circuits with a line
location: the same events as "SC loc err" in summarize.py. The graph*.pickle in aux\\ is read with pickle:
only point --data at the dataset you downloaded.
"""
import argparse
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_pids import load_family, make_split  # noqa: E402

A = np.exp(2j * np.pi / 3)
LINE = re.compile(r"^MainLn(\d+)-(\d+)")
BUS = re.compile(r"MainBus(\d+)_")
LOOPS = ("AG", "BG", "CG", "AB", "BC", "CA", "ABC")
LOOP_PH = {"AG": (0,), "BG": (1,), "CG": (2,), "AB": (0, 1), "BC": (1, 2), "CA": (2, 0), "ABC": (0, 1, 2)}
PAIR_WITHOUT = (LOOPS.index("BC"), LOOPS.index("CA"), LOOPS.index("AB"))
KIND = {0: "1ph-g", 1: "1ph-g", 2: "1ph-g", 3: "2ph", 4: "2ph", 5: "2ph", 6: "2ph-g", 7: "2ph-g", 8: "2ph-g", 9: "3ph"}
WINDOWS = ("decision", "half", "cycle1", "cycle2")
SNRS = (20, 30, 40, 50, 60, 0)
ZERR = (-0.10, -0.05, 0.0, 0.05, 0.10)
PIDS_TAG = "{pre}{split}_base-pids_pidsI+dI+V+dV-ldI_evemt_L192p32d1_hpg+el+fc+fl_sw1_nocw_s{seed}_pred.csv"


def read_lines(graph):
    """{line: (length_km, z1 ohm/km, z0 ohm/km)} from MainLn*_param_dict edge attributes."""
    out = {}
    for *_, attrs in graph.edges(data=True):
        for k, v in attrs.items():
            if not k.endswith("_param_dict") or k.endswith("_typ_param_dict") or not k.startswith("MainLn"):
                continue
            if not isinstance(v, dict) or not all(isinstance(v.get(q), (int, float))
                                                  for q in ("length", "rline", "xline", "rline0", "xline0")):
                continue
            out[k[:-len("_param_dict")]] = (float(v["length"]), complex(v["rline"], v["xline"]),
                                            complex(v["rline0"], v["xline0"]))
    return out


def phasor(seg, half=False):
    """seg (n, T, C) -> RMS fundamental phasors (n, C); T = N (full cycle) or N/2 (half cycle, half=True)."""
    T = seg.shape[1]
    Ncyc = 2 * T if half else T
    k = np.exp(-2j * np.pi * np.arange(T) / Ncyc)
    return (np.sqrt(2.0) * 2 / Ncyc if half else np.sqrt(2.0) / Ncyc) * np.einsum("ntc,t->nc", seg, k)


def pos(x):
    return (x[:, 0] + A * x[:, 1] + A ** 2 * x[:, 2]) / 3


def one_terminal(v, i, z1tot, k0):
    mag = np.abs(i)
    big = np.where(mag.max(1) > 0, mag.max(1), 1.0)
    inv = mag >= 0.5 * big[:, None]
    n_inv = inv.sum(1)
    grounded = np.abs(i.sum(1)) > 0.1 * big
    loop = np.full(len(i), LOOPS.index("ABC"))
    single = (n_inv <= 1) | ((n_inv == 3) & grounded)
    loop[single] = mag.argmax(1)[single]
    pair = n_inv == 2
    loop[pair] = np.array(PAIR_WITHOUT)[np.argmin(inv, 1)[pair]]
    num, den = np.ones(len(i), complex), np.ones(len(i), complex)
    res = i.sum(1)
    for c, nm in enumerate(LOOPS):
        r = loop == c
        if not r.any():
            continue
        ph = LOOP_PH[nm]
        if len(ph) == 1:
            num[r], den[r] = v[r, ph[0]], i[r, ph[0]] + k0[r] * res[r]
        elif len(ph) == 2:
            num[r], den[r] = v[r, ph[0]] - v[r, ph[1]], i[r, ph[0]] - i[r, ph[1]]
        else:
            num[r], den[r] = pos(v[r]), pos(i[r])
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * (num / den).imag / z1tot.imag


def two_terminal(vs, is_, vr, ir, z1tot, sign=1):
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (pos(vs) - pos(vr) + z1tot * sign * pos(ir)) / (z1tot * (pos(is_) + sign * pos(ir)))
    return 100 * m.real


class Grid:
    def __init__(self, info, params):
        self.params, self.elem = params, info["ELEM"]
        self.ends = {}
        for k, m in enumerate(info["meters"]):
            b = BUS.match(m)
            if b:
                self.ends.setdefault(m.split("_", 1)[1], {})[int(b.group(1))] = 6 * k

    def usable(self, ln):
        return bool(LINE.match(ln)) and ln in self.params and ln in self.ends

    def geometry(self, lines, zscale=1.0):
        near, far, z1t, k0 = [], [], [], []
        for ln in lines:
            m = LINE.match(ln)
            lo, hi = sorted((int(m.group(1)), int(m.group(2))))
            near.append(self.ends[ln].get(lo, -1))
            far.append(self.ends[ln].get(hi, -1))
            L_, z1, z0 = self.params[ln]
            z1t.append(L_ * z1 * zscale)
            k0.append((z0 - z1) / (3 * z1))
        return np.array(near), np.array(far), np.array(z1t), np.array(k0)


def locate(P, geo, method, sign):
    """Estimate in % from the lower-numbered bus for each event; P (n, C) phasors."""
    near, far, z1t, k0 = geo
    n = len(near)
    rows = np.arange(n)[:, None]
    g = lambda off, q: P[rows, np.maximum(off, 0)[:, None] + np.array(q)[None]]
    vn, inear, vf, ifar = g(near, (3, 4, 5)), g(near, (0, 1, 2)), g(far, (3, 4, 5)), g(far, (0, 1, 2))
    d_near = one_terminal(vn, inear, z1t, k0)
    d_far = 100 - one_terminal(vf, ifar, z1t, k0)
    d1 = np.where(near >= 0, d_near, d_far)
    if method == "two-terminal":
        d2 = two_terminal(vn, inear, vf, ifar, z1t, sign)
        d1 = np.where((near >= 0) & (far >= 0), d2, d1)
    return np.clip(np.where(np.isfinite(d1), d1, 50.0), 0, 100)


def pids_preds(runs, grid, split, set_name):
    """[{sim_idx: (el_hat, fl_hat)}] for each available seed of the final PIDS-Net."""
    out = []
    pre = "" if grid == "DoubleLine" else f"{grid}_"
    for s in range(3):
        f = Path(runs) / PIDS_TAG.format(pre=pre, split=split, seed=s)
        if f.exists():
            p = pd.read_csv(f)
            p = p[p.set == set_name]
            out.append(dict(zip(p.sim_idx, zip(p.el_hat, p.fl_hat))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--runs", default="runs")
    p.add_argument("--grid", default="DoubleLine")
    p.add_argument("--L", type=int, default=192)
    p.add_argument("--pre", type=int, default=32)
    p.add_argument("--snr", type=float, default=30)
    p.add_argument("--far_sign", type=int, default=1, help="+1: far-end current into the line (EvEMTBench)")
    a = p.parse_args()
    aux = Path(a.data) / "adapt_grid" / "npy" / a.grid / "aux"
    found = sorted(aux.glob("graph*.pickle"))          # graph.pickle (EvEMTBench) or graph_grid0.pickle (raw tar)
    if not found:
        sys.exit(f"no graph*.pickle in {aux}")
    with open(found[0], "rb") as fh:
        params = read_lines(pickle.load(fh))
    Xa, ya, info = load_family(a.data, "adapt_grid", a.grid)
    Xb, yb, _ = load_family(a.data, "benchmark", a.grid)
    G = Grid(info, params)
    elem_lines = [e for e in info["ELEM"] if LINE.match(e)]
    miss = [e for e in elem_lines if not G.usable(e)]
    print(f"{a.grid}: {len(params)} lines with parameters in {found[0]}; {len(elem_lines)} line classes"
          + (f"; NOT usable: {miss}" if miss else ""))
    sets = {"official / test": (Xa, ya, make_split("official", ya, 1, a.grid)["test"], "official", "test"),
            "official / benchmark": (Xb, yb, np.arange(len(yb)), "official", "benchmark"),
            "rf / test": (Xa, ya, make_split("rf", ya, 1, a.grid)["test"], "rf", "test")}
    N, O = info["N"], info["onset"]
    dec_end = O + a.L - a.pre
    wins = {"decision": (dec_end - N, dec_end, False), "half": (dec_end - N // 2, dec_end, True),
            "cycle1": (O, O + N, False), "cycle2": (O + N, O + 2 * N, False)}
    rng = np.random.default_rng(123)
    R = defaultdict(list)          # key -> list of absolute errors
    kinds = defaultdict(list)
    meta = {}
    for sn, (X, y, idx, split, set_name) in sets.items():
        ev = [i for i in idx if 0 <= y.fc.iat[i] <= 4 and np.isfinite(y["loc"].iat[i])
              and 0 <= y.elem.iat[i] < len(G.elem) and G.usable(G.elem[int(y.elem.iat[i])])]
        preds = pids_preds(a.runs, a.grid, split, set_name)
        meta[sn] = (len(ev), len(preds))
        for s0 in range(0, len(ev), 256):
            ch = ev[s0:s0 + 256]
            seg0 = np.asarray(X[ch], dtype=np.float64)
            true = 100 * y["loc"].to_numpy()[ch]
            tl = [G.elem[int(e)] for e in y.elem.to_numpy()[ch]]
            kd = [KIND.get(int(q), "?") for q in y.pg.to_numpy()[ch]]
            geo = {z: G.geometry(tl, 1 + z) for z in ZERR}
            reg = seg0[:, O - a.pre - N:O - a.pre + a.L]
            pw = (reg ** 2).mean(1, keepdims=True)
            for snr in SNRS:
                seg = seg0 + np.sqrt(pw / 10 ** (snr / 10)) * rng.standard_normal(seg0.shape) if snr else seg0
                P = {w: phasor(seg[:, b0:b1], h) for w, (b0, b1, h) in wins.items()}
                for w in WINDOWS:
                    for meth in ("two-terminal", "one-terminal"):
                        if meth == "one-terminal" and snr not in (a.snr, 0):
                            continue
                        e = np.abs(locate(P[w], geo[0.0], meth, a.far_sign) - true)
                        R[("A", sn, snr, meth, w)] += list(e)
                        if meth == "two-terminal" and snr == a.snr and sn == "rf / test":
                            for k_, v in zip(kd, e):
                                kinds[(k_, w)].append(v)
                if snr == a.snr:
                    for z in ZERR:
                        for w in ("decision", "cycle2"):
                            R[("C", sn, z, w)] += list(np.abs(locate(P[w], geo[z], "two-terminal", a.far_sign) - true))
                    sims = y.sim_idx.to_numpy()[ch]
                    for si, pr in enumerate(preds):
                        el = [pr.get(s, (-1, np.nan)) for s in sims]
                        own = np.array([100 * f for _, f in el])
                        pl = [G.elem[int(e)] if 0 <= e < len(G.elem) else "none" for e, _ in el]
                        ok = np.array([G.usable(q) for q in pl])
                        R[("D", sn, si, "pids")] += list(np.abs(own - true))
                        R[("D", sn, si, "right")] += list((np.array(pl) == np.array(tl)).astype(float))
                        if ok.any():
                            g2 = G.geometry([q for q, o in zip(pl, ok) if o])
                            for w in ("cycle1", "cycle2"):
                                est = own.copy()
                                est[ok] = locate(P[w][ok], g2, "two-terminal", a.far_sign)
                                R[("D", sn, si, w)] += list(np.abs(est - true))
                        else:
                            for w in ("cycle1", "cycle2"):
                                R[("D", sn, si, w)] += list(np.abs(own - true))
    mean = lambda k: np.mean(R[k]) if R[k] else np.nan
    med = lambda k: np.median(R[k]) if R[k] else np.nan
    snr_txt = lambda s: f"{s:g} dB" if s else "none"

    print("\nMean (median) absolute location error, % of line length, short circuits on lines.")
    print("PIDS-Net decides at +16.7 ms without being told the line; tables A-C give the impedance method the true line.")
    print("\n## A. Both methods, all windows (oracle line)\n")
    print("| set | noise | method | n | decision (+16.7 ms) | half cycle (+16.7 ms) | cycle 1 (+20 ms) | cycle 2 (+40 ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for sn in sets:
        for snr in (a.snr, 0):
            for meth in ("two-terminal", "one-terminal"):
                cells = [f"{mean(('A', sn, snr, meth, w)):.2f} ({med(('A', sn, snr, meth, w)):.2f})" for w in WINDOWS]
                print(f"| {sn} | {snr_txt(snr)} | {meth} | {meta[sn][0]} | " + " | ".join(cells) + " |")
    print("\n## B. Two-terminal method against test noise (oracle line), mean error\n")
    print("| set | window | " + " | ".join(snr_txt(s) for s in SNRS) + " |")
    print("|---|---|" + "---|" * len(SNRS))
    for sn in sets:
        for w in ("decision", "cycle2"):
            print(f"| {sn} | {w} | " + " | ".join(f"{mean(('A', sn, s, 'two-terminal', w)):.2f}" for s in SNRS) + " |")
    print(f"\n## C. Two-terminal method with a line-impedance error (oracle line, {a.snr:g} dB), mean error\n")
    print("| set | window | " + " | ".join(f"{100 * z:+.0f} %" for z in ZERR) + " |")
    print("|---|---|" + "---|" * len(ZERR))
    for sn in sets:
        for w in ("decision", "cycle2"):
            print(f"| {sn} | {w} | " + " | ".join(f"{mean(('C', sn, z, w)):.2f}" for z in ZERR) + " |")
    print(f"\n## D. No oracle: PIDS-Net element -> two-terminal refinement ({a.snr:g} dB), mean over seeds\n")
    print("| set | seeds | PIDS-Net alone (+16.7 ms) | right line % | + two-terminal, cycle 1 (+20 ms) | + two-terminal, cycle 2 (+40 ms) |")
    print("|---|---|---|---|---|---|")
    for sn in sets:
        ns = meta[sn][1]
        if not ns:
            print(f"| {sn} | 0 | (no PIDS-Net prediction files found in {a.runs}) | | | |")
            continue
        avg = lambda t: np.mean([mean(("D", sn, s, t)) for s in range(ns)])
        print(f"| {sn} | {ns} | {avg('pids'):.2f} | {100 * avg('right'):.1f} | {avg('cycle1'):.2f} | {avg('cycle2'):.2f} |")
    print(f"\n## E. R_f split test (R_f > 35 ohm), {a.snr:g} dB, two-terminal method (oracle line), mean error by fault kind\n")
    ks = sorted({k for k, _ in kinds})
    print("| kind | " + " | ".join(WINDOWS) + " |")
    print("|---|" + "---|" * len(WINDOWS))
    for k_ in ks:
        print(f"| {k_} | " + " | ".join(f"{np.mean(kinds[(k_, w)]):.2f}" for w in WINDOWS) + " |")


if __name__ == "__main__":
    main()
