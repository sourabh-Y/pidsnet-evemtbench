r"""Train and evaluate PIDS-Net on onset-anchored EvEMTBench DoubleLine windows.

Inputs: the slabs made by make_windows.py for adapt_grid (training pool) and benchmark.
Front end (fixed, no weights): window of L samples starting `pre` samples before onset,
the same window one cycle earlier, optional block mean (dec), Clarke per meter, groups
I / dI / V / dV, each divided by its own peak over the window (per-window normalization).
Two streams (no shared weights): type stream (default I+dI) -> fault type head(s);
location stream (default dI) -> faulted element head (+ optional location regression).

Heads (--heads, comma list):
  pg  phase-ground type, 11 classes: AG BG CG AB BC CA ABG BCG CAG ABC + NF (switching event)
  el  faulted element, 8 classes: 4 line circuits, 3 buses, none (switching event)
  fc  EvEMTBench fault class (7, arc / incipient variants), faults only
  fl  location along the faulted line (0-1, sigmoid), line faults only

Splits (--split):
  official  committed EvEMTBench held_out split (adapt_grid train/val/test) + benchmark family
  rf        R_f shift: short circuits with R_f <= 20 ohm for training, > 35 ohm for test
  load      load shift: Ld2 P <= 200 MW for training, > 240 MW for test
  grnd      grounding shift: solid + resistive for training, resonant for test
Shift splits use adapt_grid only (fixed split seed, validation = 15 % of the training pool).

Training as in the PIDS-Net paper: Adam 1e-3 (eps 1e-7), batch 32, 150 epochs, 5-epoch
warm-up, clipping 1.0, fp16 on GPU, best validation loss kept; noise SNR 20-40 dB fresh in
training, fixed 30 dB for validation and test.

Example (from the repository root):
  python code\train_pids.py --split official --seed 0 --gpu 0
  python code\train_pids.py --split rf --seed 0 --gpu 0 --heads pg,el,fc,fl
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

NOUT = {"pg": 11, "el": 8, "fc": 7, "fl": 1}   # el / fc are set per grid by configure()
NF, NONE = 10, 7


def configure(info):
    """Set the element / fault-class head sizes from a grid's info.json (DoubleLine: 8 / 7)."""
    global NONE
    NOUT["el"] = len(info.get("ELEM", range(8)))
    NOUT["fc"] = len(info.get("FC", range(7)))
    NONE = NOUT["el"] - 1
SHC = [0, 1, 2, 3, 4]                       # fc indices of the short-circuit types
CL = [[2 / 3, -1 / 3, -1 / 3], [0, 1 / math.sqrt(3), -1 / math.sqrt(3)], [1 / 3, 1 / 3, 1 / 3]]


# ----------------------------------------------------------------------------- arguments
def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="root holding <family>/onset/<grid>")
    p.add_argument("--grid", default="DoubleLine", help="DoubleLine, CigreMVGrid, ...")
    p.add_argument("--split", default="official", choices=["official", "rf", "load", "grnd"])
    p.add_argument("--model", default="pids", choices=["pids", "single"])
    p.add_argument("--type_feat", default="I_dI")
    p.add_argument("--loc_feat", default="dI")
    p.add_argument("--heads", default="pg,el")
    p.add_argument("--L", type=int, default=192, help="window length in samples at 9.6 kHz")
    p.add_argument("--pre", type=int, default=32, help="samples before onset inside the window")
    p.add_argument("--dec", type=int, default=1, help="block-mean decimation factor")
    p.add_argument("--switching", type=int, default=1, help="include switching events (class NF / none)")
    p.add_argument("--snr_tr", type=float, nargs=2, default=[20, 40])
    p.add_argument("--snr_te", type=float, default=30, help="<= 0: no noise")
    p.add_argument("--jitter_tr", type=int, default=0, help="trigger error in training, +-samples")
    p.add_argument("--jitter_te", type=int, default=0, help="trigger error at test, +-samples")
    p.add_argument("--fl_w", type=float, default=1.0)
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0, help="-1: CPU")
    p.add_argument("--limit", type=int, default=0, help="debug: cap training episodes")
    p.add_argument("--out", default="runs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--eval_only", action="store_true",
                   help="load runs/<tag>.pt and re-score (e.g. with other --snr_te / --jitter_te)")
    return p


def tag_of(a):
    t = (f"{a.split}_{a.model}_t{a.type_feat.replace('_', '+')}_l{a.loc_feat.replace('_', '+')}"
         f"_L{a.L}p{a.pre}d{a.dec}_h{a.heads.replace(',', '+')}_sw{a.switching}")
    if a.jitter_tr:
        t += f"_jt{a.jitter_tr}"
    if a.width != 1:
        t += f"_x{a.width:g}"
    if a.grid != "DoubleLine":
        t = f"{a.grid}_" + t
    return t + f"_s{a.seed}"


# ----------------------------------------------------------------------------- data
def load_family(root, fam, grid="DoubleLine"):
    d = Path(root) / fam / "onset" / grid
    return np.load(d / "X.npy", mmap_mode="r"), pd.read_csv(d / "y.csv"), json.load(open(d / "info.json"))


def strat_split(idx, labels, frac, rng):
    a, b = [], []
    for c in np.unique(labels):
        ii = rng.permutation(idx[labels == c])
        k = int(round(len(ii) * frac))
        b += list(ii[:k])
        a += list(ii[k:])
    return np.sort(np.array(a, int)), np.sort(np.array(b, int))


def make_split(name, y, switching, grid="DoubleLine"):
    keep = np.ones(len(y), bool) if switching else (y["is_fault"].to_numpy() == 1)
    if name == "official":
        return {p: np.flatnonzero(keep & (y["official"].to_numpy() == p)) for p in ("train", "val", "test")}
    rng = np.random.default_rng(0)                 # fixed: the same split for every model seed
    idx, et = np.flatnonzero(keep), y["event_type"].to_numpy()
    if name == "rf":
        shc = y["fc"].isin(SHC).to_numpy()
        rf = y["rf"].to_numpy()
        other = idx[~shc[idx]]
        o_tr, o_te = strat_split(other, et[other], 0.3, rng)
        pool = np.concatenate([idx[shc[idx] & (rf[idx] <= 20)], o_tr])
        test = np.concatenate([idx[shc[idx] & (rf[idx] > 35)], o_te])
    elif name == "load":
        lp = y["load_p"].to_numpy()
        # DoubleLine: Ld2 <= 200 MW / > 240 MW (= 50th / 70th percentile of 100-300 MW); other grids:
        # the same percentiles of the total load
        lo, hi = (200, 240) if grid == "DoubleLine" else np.quantile(lp[idx], [0.5, 0.7])
        pool, test = idx[lp[idx] <= lo], idx[lp[idx] > hi]
    else:  # grnd
        g = y["grnd"].astype(str).to_numpy()
        pool, test = idx[g[idx] != "resonant"], idx[g[idx] == "resonant"]
    tr, va = strat_split(pool, et[pool], 0.15, rng)
    return {"train": tr, "val": va, "test": np.sort(test)}


class Part:
    """One evaluation/training set held on the device."""

    def __init__(self, name, X, y, idx, device):
        idx = np.sort(np.asarray(idx, int))
        self.name, self.y = name, y.iloc[idx].reset_index(drop=True)
        self.x = torch.from_numpy(np.ascontiguousarray(X[idx])).to(device)
        t = lambda c, dt=torch.long: torch.as_tensor(self.y[c].to_numpy().copy(), dtype=dt, device=device)
        self.t = {"pg": t("pg"), "el": t("elem"), "fc": t("fc"),
                  "fl": torch.as_tensor(np.nan_to_num(self.y["loc"].to_numpy(), nan=-1.0),
                                        dtype=torch.float32, device=device)}

    def __len__(self):
        return len(self.y)


# ----------------------------------------------------------------------------- front end
class Frontend:
    def __init__(self, info, a, device):
        self.N, self.onset, self.L, self.pre, self.dec = info["N"], info["onset"], a.L, a.pre, a.dec
        self.nm = len(info["meters"])
        self.C = torch.tensor(CL, device=device)
        self.tg, self.lg = a.type_feat.split("_"), a.loc_feat.split("_")
        self.device = device
        assert a.L % a.dec == 0, "L must be a multiple of dec"
        assert a.pre + max(a.jitter_tr, a.jitter_te) <= info["pre_max"], "pre + jitter > pre_max"
        assert a.L - a.pre + max(a.jitter_tr, a.jitter_te) <= info["post_max"], "window runs past post_max"

    def region(self, x, jitter, gen):
        B = x.shape[0]
        j = (torch.randint(-jitter, jitter + 1, (B,), device=self.device, generator=gen)
             if jitter else torch.zeros(B, dtype=torch.long, device=self.device))
        start = self.onset - self.pre + j - self.N                      # region = previous cycle + window
        ii = start[:, None] + torch.arange(self.N + self.L, device=self.device)[None]
        return torch.gather(x, 1, ii[:, :, None].expand(-1, -1, x.shape[2]))

    @staticmethod
    def noise(r, snr, gen):
        """snr: (B,) dB; per-channel power over the region."""
        p = r.pow(2).mean(1, keepdim=True)
        sd = torch.sqrt(p / 10 ** (snr[:, None, None] / 10))
        return r + sd * torch.randn(r.shape, device=r.device, generator=gen)

    def __call__(self, x, jitter=0, snr=None, gen=None):
        r = self.region(x.float(), jitter, gen)
        if snr is not None:
            r = self.noise(r, snr, gen)
        cur, prev = r[:, self.N:], r[:, :self.L]
        B = r.shape[0]
        if self.dec > 1:
            cur = cur.reshape(B, self.L // self.dec, self.dec, -1).mean(2)
            prev = prev.reshape(B, self.L // self.dec, self.dec, -1).mean(2)
        T = cur.shape[1]
        cur, prev = cur.reshape(B, T, self.nm, 6), prev.reshape(B, T, self.nm, 6)
        Ic, Ip = cur[..., :3] @ self.C.T, prev[..., :3] @ self.C.T
        Vc, Vp = cur[..., 3:] @ self.C.T, prev[..., 3:] @ self.C.T
        g = {"I": Ic, "dI": Ic - Ip, "V": Vc, "dV": Vc - Vp}

        def stack(groups):
            out = []
            for k in groups:
                v = g[k].reshape(B, T, -1)
                out.append(v / (v.abs().amax((1, 2), keepdim=True) + 1e-6))   # per-window peak
            return torch.cat(out, 2).transpose(1, 2).contiguous()           # (B, C, T)
        return stack(self.tg), stack(self.lg)


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(cin, cin, 7, s, 3, groups=cin, bias=False), nn.BatchNorm1d(cin),
            nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.SiLU(),
            nn.Conv1d(cout, cout, 7, 1, 3, groups=cout, bias=False),
            nn.Conv1d(cout, cout, 1, bias=False), nn.BatchNorm1d(cout))
        self.sc = (nn.Identity() if cin == cout and s == 1 else
                   nn.Sequential(nn.Conv1d(cin, cout, 1, s, bias=False), nn.BatchNorm1d(cout)))

    def forward(self, x):
        return F.silu(self.f(x) + self.sc(x))


class Stream(nn.Module):
    def __init__(self, cin, width=1.0):
        super().__init__()
        ch = [max(8, int(round(c * width))) for c in (32, 32, 48, 64, 96, 128)]
        self.stem = nn.Sequential(nn.Conv1d(cin, ch[0], 7, 1, 3, bias=False), nn.BatchNorm1d(ch[0]), nn.SiLU())
        self.blocks = nn.Sequential(*[Block(ci, co, s) for ci, co, s in zip(ch[:-1], ch[1:], (1, 2, 2, 2, 2))])
        self.out_dim = 2 * ch[-1]

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], 1)


def head(d, k):
    return nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, k))


class Net(nn.Module):
    TYPE_HEADS = ("pg", "fc")

    def __init__(self, ct, cl, heads, two_stream=True, width=1.0):
        super().__init__()
        self.ts = Stream(ct, width)
        self.ls = Stream(cl, width) if two_stream else None
        self.heads = nn.ModuleDict({h: head(self.ts.out_dim, NOUT[h]) for h in heads})

    def forward(self, xt, xl):
        ft = self.ts(xt)
        fl = self.ls(xl) if self.ls is not None else ft
        return {h: m(ft if h in self.TYPE_HEADS else fl) for h, m in self.heads.items()}


def loss_fn(out, t, fl_w):
    B = t["pg"].shape[0]
    loss = 0.0
    for h, o in out.items():
        o = o.float()
        if h in ("pg", "el"):
            loss = loss + F.cross_entropy(o, t[h], reduction="sum") / B
        elif h == "fc":
            m = t["fc"] >= 0
            if m.any():
                loss = loss + F.cross_entropy(o[m], t["fc"][m], reduction="sum") / B
        elif h == "fl":
            m = t["fl"] >= 0
            if m.any():
                loss = loss + fl_w * F.smooth_l1_loss(torch.sigmoid(o[m, 0]), t["fl"][m], beta=0.02,
                                                      reduction="sum") / B
    return loss


# ----------------------------------------------------------------------------- train / predict
def batches(n, bs, shuffle, gen=None, device="cpu"):
    order = torch.randperm(n, generator=gen, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, bs):
        yield order[i:i + bs]


@torch.no_grad()
def run_eval(model, fe, part, a, device, amp, want_pred=False):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(123)              # fixed noise and jitter
    tot, outs = 0.0, {h: [] for h in model.heads}
    for b in batches(len(part), 512, False, device=device):
        snr = torch.full((len(b),), a.snr_te, device=device) if a.snr_te > 0 else None
        xt, xl = fe(part.x[b], a.jitter_te, snr, gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            o = model(xt, xl)
        tb = {k: v[b] for k, v in part.t.items()}
        tot += float(loss_fn(o, tb, a.fl_w)) * len(b)
        if want_pred:
            for h in o:
                outs[h].append((torch.sigmoid(o[h].float()) if h == "fl" else torch.softmax(o[h].float(), 1)).cpu())
    pred = {h: torch.cat(v).numpy() for h, v in outs.items()} if want_pred else None
    return tot / max(len(part), 1), pred


def fit(model, fe, tr, va, a, device, amp, log=print):
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-7)
    steps = max(1, a.warmup * math.ceil(len(tr) / a.batch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / steps)) if a.warmup else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    best, best_ep, best_state, hist = math.inf, 0, None, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for b in batches(len(tr), a.batch, True, gen, device):
            if len(b) < 2:
                continue
            snr = (torch.rand(len(b), device=device, generator=gen) * (a.snr_tr[1] - a.snr_tr[0]) + a.snr_tr[0]
                   if a.snr_tr[1] > 0 else None)
            xt, xl = fe(tr.x[b], a.jitter_tr, snr, gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = model(xt, xl)
            loss = loss_fn(o, {k: v[b] for k, v in tr.t.items()}, a.fl_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if a.clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            tl += float(loss.detach()) * len(b)
            n += len(b)
        vl, _ = run_eval(model, fe, va, a, device, amp)
        hist.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": vl})
        star = vl < best
        if star:
            best, best_ep, best_state = vl, ep, copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 10 == 0 or star:
            log(f"ep {ep:3d}  train {tl / max(n, 1):.4f}  val {vl:.4f}  {time.time() - t0:.1f}s" + ("  *" if star else ""))
    model.load_state_dict(best_state)
    return hist, best_ep


# ----------------------------------------------------------------------------- metrics
def bacc(y, yh):
    cls = np.unique(y)
    return float(np.mean([np.mean(yh[y == c] == c) for c in cls])) if len(cls) else float("nan")


def conf(y, yh, k):
    m = np.zeros((k, k), int)
    np.add.at(m, (y, yh), 1)
    return m.tolist()


def auroc(pos, neg):
    """Area under the ROC curve (Mann-Whitney, ties averaged); pos/neg are scores."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    rk = pd.Series(np.concatenate([pos, neg])).rank(method="average").to_numpy()
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(y, P):
    r = {"n": int(len(y))}
    f = y["is_fault"].to_numpy() == 1
    r["n_fault"] = int(f.sum())
    if "pg" in P:
        yt, yh = y["pg"].to_numpy(), P["pg"].argmax(1)
        r["pg_acc_fault"] = float(np.mean(yh[f] == yt[f])) if f.any() else float("nan")
        r["pg_bacc_fault"] = bacc(yt[f], yh[f])
        r["fault_as_nf"] = float(np.mean(yh[f] == NF)) if f.any() else float("nan")
        if (~f).any():
            r["nf_recall"] = float(np.mean(yh[~f] == NF))
            # threshold-free fault detection: score = 1 - P(NF); switching events are the negatives
            sc = 1.0 - P["pg"][:, NF]
            inc = f & ~y["fc"].isin(SHC).to_numpy()
            r["det_auc"] = auroc(sc[f], sc[~f])
            r["det_auc_inc"] = auroc(sc[inc], sc[~f])
            r["det_bacc"] = 0.5 * (float(np.mean(yh[f] != NF)) + r["nf_recall"]) if f.any() else float("nan")
        r["cm_pg"] = conf(yt, yh, 11)
    if "el" in P:
        yt, yh = y["elem"].to_numpy(), P["el"].argmax(1)
        r["el_acc_fault"] = float(np.mean(yh[f] == yt[f])) if f.any() else float("nan")
        r["el_bacc_fault"] = bacc(yt[f], yh[f])
        if (~f).any():
            r["none_recall"] = float(np.mean(yh[~f] == NONE))
        r["cm_el"] = conf(yt, yh, NOUT["el"])
        if "pg" in P:   # consistent decision: element 'none' only when the type head says NF
            yc = np.where(P["pg"].argmax(1) == NF, NONE, P["el"][:, :NONE].argmax(1))
            r["el_acc_fault_c"] = float(np.mean(yc[f] == yt[f])) if f.any() else float("nan")
            r["cm_el_c"] = conf(yt, yc, NOUT["el"])
    if "fc" in P:
        yt, yh = y["fc"].to_numpy(), P["fc"].argmax(1)
        r["fc_bacc"] = bacc(yt[f], yh[f])
        r["fc_acc"] = float(np.mean(yh[f] == yt[f])) if f.any() else float("nan")
        r["cm_fc"] = conf(yt[f], yh[f], NOUT["fc"])
    if "fl" in P:
        loc = y["loc"].to_numpy()
        m = ~np.isnan(loc)
        if m.any():
            err = np.abs(P["fl"][:, 0] - loc) * 100
            r["fl_mae"] = float(err[m].mean())
            r["fl_median"] = float(np.median(err[m]))
            if "el" in P:
                ok = m & (P["el"].argmax(1) == y["elem"].to_numpy())
                r["fl_mae_correct_elem"] = float(err[ok].mean()) if ok.any() else float("nan")
    # breakdowns (faults only)
    def acc_of(mask):
        out = {"n": int(mask.sum())}
        if "pg" in P:
            out["pg"] = float(np.mean(P["pg"].argmax(1)[mask] == y["pg"].to_numpy()[mask]))
        if "el" in P:
            out["el"] = float(np.mean(P["el"].argmax(1)[mask] == y["elem"].to_numpy()[mask]))
        if "fc" in P:
            out["fc"] = float(np.mean(P["fc"].argmax(1)[mask] == y["fc"].to_numpy()[mask]))
        if "fl" in P:
            loc = y["loc"].to_numpy()
            mm = mask & ~np.isnan(loc)
            if mm.any():
                out["fl_mae"] = float(np.mean(np.abs(P["fl"][mm, 0] - loc[mm])) * 100)
        return out
    shc_m = f & y["fc"].isin(SHC).to_numpy()
    if shc_m.any():
        r["shc"] = acc_of(shc_m)
    inc_m = f & ~y["fc"].isin(SHC).to_numpy()
    if inc_m.any():
        r["incipient"] = acc_of(inc_m)
    r["by_type"] = {t: acc_of(f & (y["event_type"].to_numpy() == t)) for t in sorted(y["event_type"][f].unique())}
    r["by_grnd"] = {g: acc_of(f & (y["grnd"].astype(str).to_numpy() == g)) for g in sorted(y["grnd"].astype(str)[f].unique())}
    shc = f & y["fc"].isin(SHC).to_numpy()
    rf = y["rf"].to_numpy()
    r["by_rf"] = {f"{lo}-{hi}": acc_of(shc & (rf > lo) & (rf <= hi))
                  for lo, hi in ((0, 5), (5, 20), (20, 35), (35, 50)) if (shc & (rf > lo) & (rf <= hi)).any()}
    return r


def summary(name, r):
    s = f"{name:10s} n={r['n']:5d}"
    if "shc" in r:
        sh = r["shc"]
        s += (f"  [short circuits: type {sh.get('pg', float('nan')) * 100:.2f} element {sh.get('el', float('nan')) * 100:.2f}"
              + (f" FL {sh['fl_mae']:.2f}" if "fl_mae" in sh else "") + "]")
    for k, lab in (("pg_acc_fault", "type"), ("pg_bacc_fault", "type bal"), ("nf_recall", "NF rec"),
                   ("el_acc_fault", "element"), ("el_acc_fault_c", "element(c)"), ("none_recall", "none rec"),
                   ("fc_bacc", "FC bal"),
                   ("fl_mae", "FL MAE %"), ("fl_mae_correct_elem", "FL MAE|el ok")):
        if k in r:
            v = r[k]
            s += f"  {lab} {v * 100:.2f}" if "mae" not in k else f"  {lab} {v:.2f}"
    return s


# ----------------------------------------------------------------------------- main
def main():
    a = parser().parse_args()
    tag = tag_of(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{tag}.json").exists() and not a.force and not a.eval_only:
        print(f"{tag}: already done")
        return
    print(f"=== {tag} ===")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(f"cuda:{a.gpu}" if a.gpu >= 0 else "cpu")
    amp = device.type == "cuda"

    Xa, ya, info = load_family(a.data, "adapt_grid", a.grid)
    configure(info)
    sp = make_split(a.split, ya, a.switching, a.grid)
    if a.limit:
        sp["train"] = np.random.default_rng(0).permutation(sp["train"])[:a.limit]
    parts = {k: Part(k, Xa, ya, v, device) for k, v in sp.items()}
    if a.split == "official":
        Xb, yb, _ = load_family(a.data, "benchmark", a.grid)
        keep = np.ones(len(yb), bool) if a.switching else (yb["is_fault"].to_numpy() == 1)
        parts["benchmark"] = Part("benchmark", Xb, yb, np.flatnonzero(keep), device)
    print("sizes:", {k: len(v) for k, v in parts.items()})

    fe = Frontend(info, a, device)
    heads = a.heads.split(",")
    ct, cl = (len(a.type_feat.split("_")) * 3 * fe.nm, len(a.loc_feat.split("_")) * 3 * fe.nm)
    model = Net(ct, cl, heads, two_stream=a.model == "pids", width=a.width).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{n_par:,d} parameters; type input {ct} ch, location input {cl} ch, {a.L // a.dec} samples")

    t0 = time.time()
    if a.eval_only:
        model.load_state_dict(torch.load(out / f"{tag}.pt", map_location=device))
        hist, best_ep = [], -1
        name = f"{tag}_eval_snr{a.snr_te:g}_j{a.jitter_te}"
    else:
        hist, best_ep = fit(model, fe, parts["train"], parts["val"], a, device, amp)
        name = tag
    res = {"tag": tag, "args": vars(a), "params": n_par, "best_epoch": best_ep,
           "minutes": (time.time() - t0) / 60, "sizes": {k: len(v) for k, v in parts.items()}, "history": hist}
    preds = []
    for k in [k for k in parts if k not in ("train",)]:
        _, P = run_eval(model, fe, parts[k], a, device, amp, want_pred=True)
        res[k] = metrics(parts[k].y, P)
        print(summary(k, res[k]))
        df = parts[k].y[["sim_idx", "family", "event_type", "pg", "elem", "fc", "loc", "rf", "grnd", "load_p"]].copy()
        df["set"] = k
        for h, v in P.items():
            df[f"{h}_hat"] = v[:, 0] if h == "fl" else v.argmax(1)
        preds.append(df)
    if not a.eval_only:
        torch.save(model.state_dict(), out / f"{tag}.pt")
    pd.concat(preds).to_csv(out / f"{name}_pred.csv", index=False)
    json.dump(res, open(out / f"{name}.json", "w"), indent=1)
    print(f"saved {out / name}.json  ({res['minutes']:.1f} min, best epoch {best_ep})")


if __name__ == "__main__":
    main()
