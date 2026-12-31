r"""Baselines on the same onset-anchored windows as PIDS-Net.

Models: the EvEMTBench deep baselines CNN, ResNet, TST, GRU and MLP. Their network definitions
are copied from the EvEMTBench benchmark (github.com/EvEMTBench/evemtbench-benchmark, MIT licence,
(c) J. Oelhaf et al.); only their final linear layer is replaced by the same four heads PIDS-Net
uses (type 11, element 8, EvEMTBench fault class 7, location along the line).

Inputs (--input):
  raw   the window of phase currents and voltages at the 8 line meters (48 channels),
        per-channel standardization fitted on the training windows (EvEMTBench's own input)
  pids  the PIDS-Net front-end features (--feat, default I_dI_V_dV), to separate the effect of
        the front end from the effect of the network

Training (--regime):
  evemt EvEMTBench's regime: AdamW 1e-3 (weight decay 1e-4), cosine schedule, 60 epochs, batch 256,
        early stopping on validation loss (patience 12), inverse-frequency class weights,
        standardized regression target
  pids  the PIDS-Net regime (Adam, 150 epochs, batch 32, warm-up, clipping, best validation loss)

Same splits, window, noise (SNR 20-40 dB in training, 30 dB at test), trigger jitter and metrics
as train_pids.py, which must sit in the same folder.

Examples (from the repository root):
  python code\train_base.py --model resnet --split official --seed 0 --gpu 0
  python code\train_base.py --model cnn --input pids --split rf --seed 0 --gpu 0
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))   # train_pids.py sits next to this file
from train_pids import NOUT, Frontend, Part, Stream, configure, load_family, make_split, metrics, summary
from train_pids import head as pids_head


# ----------------------------------------------------------------------------- EvEMTBench trunks
class CNN(nn.Module):
    """EvEMTBench _CNN: dilated 1-D convolutions + global average pooling."""

    def __init__(self, cin, L, width=64):
        super().__init__()

        def block(ci, co, k, d):
            return nn.Sequential(nn.Conv1d(ci, co, k, dilation=d, padding=d * (k - 1) // 2),
                                 nn.BatchNorm1d(co), nn.ReLU(inplace=True))
        self.f = nn.Sequential(block(cin, width, 7, 1), block(width, width, 5, 2), block(width, 2 * width, 3, 4),
                               nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.out_dim, self.dropout = 2 * width, 0.3

    def forward(self, x):
        return self.f(x)


class _ResBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        conv = lambda a, b, k: nn.Sequential(nn.Conv1d(a, b, k, padding="same", bias=False), nn.BatchNorm1d(b))
        self.c1, self.c2, self.c3 = conv(ci, co, 8), conv(co, co, 5), conv(co, co, 3)
        self.short = nn.Sequential(nn.Conv1d(ci, co, 1, bias=False), nn.BatchNorm1d(co)) if ci != co else nn.Identity()

    def forward(self, x):
        h = torch.relu(self.c1(x))
        h = torch.relu(self.c2(h))
        return torch.relu(self.c3(h) + self.short(x))


class ResNet(nn.Module):
    """EvEMTBench _ResNet (Wang et al. 2017 time-series ResNet)."""

    def __init__(self, cin, L, width=64):
        super().__init__()
        self.f = nn.Sequential(_ResBlock(cin, width), _ResBlock(width, 2 * width), _ResBlock(2 * width, 2 * width),
                               nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.out_dim, self.dropout = 2 * width, 0.3

    def forward(self, x):
        return self.f(x)


class _BNEncoder(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.drop1, self.drop2 = nn.Dropout(p), nn.Dropout(p)
        self.norm1, self.norm2 = nn.BatchNorm1d(d, eps=1e-5), nn.BatchNorm1d(d, eps=1e-5)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))

    @staticmethod
    def _bn(norm, x):
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self._bn(self.norm1, x + self.drop1(a))
        return self._bn(self.norm2, x + self.drop2(self.ff(x)))


class TST(nn.Module):
    """EvEMTBench _TST: patch-embedded Transformer with BatchNorm (Zerveas et al. 2021)."""

    def __init__(self, cin, L, d_model=128, n_heads=8, n_layers=3, dim_ff=256, patch_len=16, stride=8):
        super().__init__()
        k = min(patch_len, L)
        s = min(stride, k)
        n_tok = (L - k) // s + 1
        self.scale = math.sqrt(d_model)
        self.embed = nn.Conv1d(cin, d_model, k, stride=s)
        self.embed_norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.empty(1, n_tok, d_model))
        nn.init.uniform_(self.pos, -0.02, 0.02)
        self.pos_drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList(_BNEncoder(d_model, n_heads, dim_ff, 0.1) for _ in range(n_layers))
        self.out_dim, self.dropout = n_tok * d_model, 0.1

    def forward(self, x):
        h = self.embed_norm(self.embed(x).transpose(1, 2) * self.scale)
        h = self.pos_drop(h + self.pos)
        for b in self.blocks:
            h = b(h)
        return F.gelu(h).flatten(1)


class GRU(nn.Module):
    """EvEMTBench _GRU: one-layer GRU, last time step."""

    def __init__(self, cin, L, hidden=128):
        super().__init__()
        self.gru = nn.GRU(cin, hidden, num_layers=1, batch_first=True)
        self.out_dim, self.dropout = hidden, 0.3

    def forward(self, x):
        out, _ = self.gru(x.transpose(1, 2))
        return out[:, -1]


class MLP(nn.Module):
    """EvEMTBench _MLP on the flattened window (512-256-128)."""

    def __init__(self, cin, L, hidden=(512, 256, 128)):
        super().__init__()
        layers, prev = [], cin * L
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3)]
            prev = h
        self.f = nn.Sequential(*layers)
        self.out_dim, self.dropout = prev, 0.3

    def forward(self, x):
        return self.f(x.flatten(1))


class PIDSTwoStream(nn.Module):
    """The PIDS-Net architecture (train_pids.Stream x 2): the input holds the type-stream channels
    followed by the location-stream channels; returns (type features, location features)."""
    two = True

    def __init__(self, ct, cl, width=1.0):
        super().__init__()
        self.ct = ct
        self.ts, self.ls = Stream(ct, width), Stream(cl, width)
        self.out_dim, self.dropout = self.ts.out_dim, 0.2

    def forward(self, x):
        return self.ts(x[:, :self.ct]), self.ls(x[:, self.ct:])


class PIDSOneStream(nn.Module):
    """Ablation: one PIDS-Net stream (width 1.3, about the same parameters as two streams) reads the
    type-stream input (I+dI+V+dV, which already holds dI) and feeds all four heads."""
    two = True

    def __init__(self, ct, width=1.3):
        super().__init__()
        self.s = Stream(ct, width)
        self.out_dim, self.dropout = self.s.out_dim, 0.2

    def forward(self, x):
        z = self.s(x)
        return z, z


TRUNKS = {"cnn": CNN, "resnet": ResNet, "tst": TST, "gru": GRU, "mlp": MLP}
TYPE_HEADS = ("pg", "fc")


class Net(nn.Module):
    def __init__(self, trunk, heads):
        super().__init__()
        self.trunk = trunk
        if getattr(trunk, "two", False):   # PIDS-Net: its own MLP heads, type heads on the type stream
            self.heads = nn.ModuleDict({h: pids_head(trunk.out_dim, NOUT[h]) for h in heads})
        else:
            self.heads = nn.ModuleDict({h: nn.Sequential(nn.Dropout(trunk.dropout), nn.Linear(trunk.out_dim, NOUT[h]))
                                        for h in heads})

    def forward(self, x):
        z = self.trunk(x)
        if isinstance(z, tuple):
            ft, fl = z
            return {h: m(ft if h in TYPE_HEADS else fl) for h, m in self.heads.items()}
        return {h: m(z) for h, m in self.heads.items()}


# ----------------------------------------------------------------------------- inputs
class Inputs:
    def __init__(self, info, a, device):
        ns = SimpleNamespace(L=a.L, pre=a.pre, dec=a.dec, jitter_tr=a.jitter_tr, jitter_te=a.jitter_te,
                             type_feat=a.feat, loc_feat=a.loc_feat)
        self.fe = Frontend(info, ns, device)
        self.mode, self.N, self.L, self.dec = a.input, info["N"], a.L, a.dec
        self.two = a.model == "pids"
        self.mu = self.sd = None

    def raw(self, x, jitter, snr, gen):
        r = self.fe.region(x.float(), jitter, gen)
        if snr is not None:
            r = self.fe.noise(r, snr, gen)
        cur = r[:, self.N:]
        if self.dec > 1:
            cur = cur.reshape(cur.shape[0], self.L // self.dec, self.dec, -1).mean(2)
        return cur

    def fit(self, part):
        if self.mode != "raw":
            return
        s = s2 = n = 0
        for i in range(0, len(part), 512):
            c = self.raw(part.x[i:i + 512], 0, None, None).double()
            s, s2, n = s + c.sum((0, 1)), s2 + (c ** 2).sum((0, 1)), n + c.shape[0] * c.shape[1]
        self.mu = (s / n).float()
        self.sd = torch.sqrt((s2 / n - (s / n) ** 2).clamp_min(1e-12)).float()

    def channels(self):
        if self.mode == "raw":
            return 6 * self.fe.nm
        ct = len(self.fe.tg) * 3 * self.fe.nm
        return (ct, len(self.fe.lg) * 3 * self.fe.nm) if self.two else ct

    def __call__(self, x, jitter=0, snr=None, gen=None):
        if self.mode == "raw":
            return ((self.raw(x, jitter, snr, gen) - self.mu) / self.sd).transpose(1, 2).contiguous()
        t, l = self.fe(x, jitter, snr, gen)
        return torch.cat([t, l], 1) if self.two else t


# ----------------------------------------------------------------------------- loss / train
class Loss:
    def __init__(self, tr, heads, weighted):
        self.w, self.heads = {}, heads
        for h in ("pg", "el", "fc"):
            if h in heads:
                t = tr.t[h][tr.t[h] >= 0]
                cnt = torch.bincount(t, minlength=NOUT[h]).float()
                w = torch.where(cnt > 0, cnt.sum() / (cnt.gt(0).sum() * cnt.clamp_min(1)), torch.ones_like(cnt))
                self.w[h] = w if weighted else None
        loc = tr.t["fl"][tr.t["fl"] >= 0]
        self.m, self.s = (float(loc.mean()), float(loc.std())) if len(loc) > 1 else (0.5, 0.3)

    def __call__(self, out, t):
        loss = 0.0
        for h, o in out.items():
            o = o.float()
            m = t[h] >= 0
            if not m.any():
                continue
            if h == "fl":
                loss = loss + F.mse_loss(o[m, 0], (t["fl"][m] - self.m) / self.s)
            else:
                loss = loss + F.cross_entropy(o[m], t[h][m], weight=self.w[h])
        return loss

    def loc(self, o):
        return (o.float() * self.s + self.m).clamp(0, 1)


def batches(n, bs, shuffle, gen=None, device="cpu"):
    order = torch.randperm(n, generator=gen, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, bs):
        yield order[i:i + bs]


@torch.no_grad()
def run_eval(model, inp, lossf, part, a, device, amp, want_pred=False):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(123)
    tot, outs = 0.0, {h: [] for h in model.heads}
    for b in batches(len(part), 512, False, device=device):
        snr = torch.full((len(b),), a.snr_te, device=device) if a.snr_te > 0 else None
        x = inp(part.x[b], a.jitter_te, snr, gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            o = model(x)
        tot += float(lossf(o, {k: v[b] for k, v in part.t.items()})) * len(b)
        if want_pred:
            for h in o:
                outs[h].append((lossf.loc(o[h]) if h == "fl" else torch.softmax(o[h].float(), 1)).cpu())
    pred = {h: torch.cat(v).numpy() for h, v in outs.items()} if want_pred else None
    return tot / max(len(part), 1), pred


def fit(model, inp, lossf, tr, va, a, device, amp, log=print):
    steps_ep = math.ceil(len(tr) / a.batch)
    if a.regime == "evemt":
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
        per_step = False
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-7)
        w = max(1, 5 * steps_ep)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / w))
        per_step = True
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    best, best_ep, best_state, hist = math.inf, 0, None, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for b in batches(len(tr), a.batch, True, gen, device):
            if len(b) < 2:
                continue
            snr = torch.rand(len(b), device=device, generator=gen) * (a.snr_tr[1] - a.snr_tr[0]) + a.snr_tr[0]
            x = inp(tr.x[b], a.jitter_tr, snr, gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = model(x)
            loss = lossf(o, {k: v[b] for k, v in tr.t.items()})
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if a.regime == "pids":
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if per_step:
                sched.step()
            tl += float(loss.detach()) * len(b)
            n += len(b)
        if not per_step:
            sched.step()
        vl, _ = run_eval(model, inp, lossf, va, a, device, amp)
        hist.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": vl})
        star = vl < best
        if star:
            best, best_ep, best_state = vl, ep, copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 10 == 0 or star:
            log(f"ep {ep:3d}  train {tl / max(n, 1):.4f}  val {vl:.4f}  {time.time() - t0:.1f}s" + ("  *" if star else ""))
        if a.patience and ep - best_ep >= a.patience:
            log(f"early stop, best epoch {best_ep}")
            break
    model.load_state_dict(best_state)
    return hist, best_ep


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(TRUNKS) + ["pids", "pids1"],
                   help="pids = the PIDS-Net two-stream architecture, pids1 = single-stream ablation "
                        "(both imply --input pids)")
    p.add_argument("--input", default="raw", choices=["raw", "pids"])
    p.add_argument("--feat", default="I_dI_V_dV", help="front-end groups for --input pids")
    p.add_argument("--loc_feat", default="dI", help="location-stream groups for --model pids")
    p.add_argument("--width", type=float, default=1.3, help="stream width for --model pids1")
    p.add_argument("--regime", default="evemt", choices=["evemt", "pids"])
    p.add_argument("--cw", type=int, default=1, help="inverse-frequency class weights in the evemt regime (0 = off)")
    p.add_argument("--data", default="data")
    p.add_argument("--grid", default="DoubleLine")
    p.add_argument("--split", default="official", choices=["official", "rf", "load", "grnd"])
    p.add_argument("--heads", default="pg,el,fc,fl")
    p.add_argument("--L", type=int, default=192)
    p.add_argument("--pre", type=int, default=32)
    p.add_argument("--dec", type=int, default=1)
    p.add_argument("--switching", type=int, default=1)
    p.add_argument("--snr_tr", type=float, nargs=2, default=[20, 40])
    p.add_argument("--snr_te", type=float, default=30)
    p.add_argument("--jitter_tr", type=int, default=0)
    p.add_argument("--jitter_te", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="runs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--eval_only", action="store_true",
                   help="load runs/<tag>.pt and re-score (e.g. with other --snr_te / --jitter_te)")
    p.add_argument("--repred", action="store_true",
                   help="load runs/<tag>.pt and rewrite only runs/<tag>_pred.csv (adds pg_hat2, p_nf, p_none)")
    a = p.parse_args(argv)
    if a.repred:
        a.eval_only = True
    if a.model in ("pids", "pids1"):
        a.input = "pids"
    ev = a.regime == "evemt"
    a.epochs = a.epochs or (60 if ev else 150)
    a.batch = a.batch or (256 if ev else 32)
    a.patience = (12 if ev else 0) if a.patience is None else a.patience

    inp_tag = a.input if a.input == "raw" else f"pids{a.feat.replace('_', '+')}"
    if a.model == "pids":
        inp_tag += f"-l{a.loc_feat.replace('_', '+')}"
    if a.model == "pids1":
        inp_tag += f"-1s-w{a.width:g}"
    tag = (f"{a.split}_base-{a.model}_{inp_tag}_{a.regime}_L{a.L}p{a.pre}d{a.dec}"
           f"_h{a.heads.replace(',', '+')}_sw{a.switching}" + (f"_jt{a.jitter_tr}" if a.jitter_tr else "")
           + ("_nocw" if ev and not a.cw else "") + f"_s{a.seed}")
    if a.grid != "DoubleLine":
        tag = f"{a.grid}_" + tag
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

    inp = Inputs(info, a, device)
    inp.fit(parts["train"])
    T = a.L // a.dec
    if a.model == "pids":
        trunk = PIDSTwoStream(*inp.channels())
    elif a.model == "pids1":
        trunk = PIDSOneStream(inp.channels(), a.width)
    else:
        trunk = TRUNKS[a.model](inp.channels(), T)
    model = Net(trunk, a.heads.split(",")).to(device)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"{n_par:,d} parameters; input {inp.channels()} ch x {T} samples; regime {a.regime}")
    lossf = Loss(parts["train"], a.heads.split(","), weighted=ev and bool(a.cw))

    t0 = time.time()
    if a.eval_only:
        model.load_state_dict(torch.load(out / f"{tag}.pt", map_location=device))
        hist, best_ep = [], -1
        name = tag if a.repred else f"{tag}_eval_snr{a.snr_te:g}_j{a.jitter_te}"
    else:
        hist, best_ep = fit(model, inp, lossf, parts["train"], parts["val"], a, device, amp)
        name = tag
    res = {"tag": tag, "args": vars(a), "params": n_par, "best_epoch": best_ep,
           "minutes": (time.time() - t0) / 60, "sizes": {k: len(v) for k, v in parts.items()}, "history": hist}
    preds = []
    for k in [k for k in parts if k != "train"]:
        _, P = run_eval(model, inp, lossf, parts[k], a, device, amp, want_pred=True)
        res[k] = metrics(parts[k].y, P)
        print(summary(k, res[k]))
        df = parts[k].y[["sim_idx", "family", "event_type", "pg", "elem", "fc", "loc", "rf", "grnd", "load_p"]].copy()
        df["set"] = k
        for h, v in P.items():
            df[f"{h}_hat"] = v[:, 0] if h == "fl" else v.argmax(1)
        if "pg" in P:   # best fault class and switching probability, for the type/location consistency rule
            df["pg_hat2"], df["p_nf"] = P["pg"][:, :-1].argmax(1), P["pg"][:, -1]
        if "el" in P:
            df["p_none"] = P["el"][:, -1]
        preds.append(df)
    if not a.eval_only:
        torch.save(model.state_dict(), out / f"{tag}.pt")
    pd.concat(preds).to_csv(out / f"{name}_pred.csv", index=False)
    if a.repred:
        print(f"rewrote {out / name}_pred.csv")
        return
    json.dump(res, open(out / f"{name}.json", "w"), indent=1)
    print(f"saved {out / name}.json  ({res['minutes']:.1f} min, best epoch {best_ep})")


if __name__ == "__main__":
    main()
