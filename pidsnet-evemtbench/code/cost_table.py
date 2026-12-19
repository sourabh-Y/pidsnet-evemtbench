"""Cost of every model per decision window (no data, no GPU): parameters, multiply-accumulates (MACs) and
single-core CPU time for one window at batch size 1, with and without the PIDS front end.

  python code\\cost_table.py > notes\\cost.txt

MACs count convolutions, linear layers, attention and GRU steps (normalisation and activations are left out,
they are small). CPU time is the median of --reps runs on one thread after a warm-up.
"""
import argparse
import statistics
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import train_base as tb  # noqa: E402
import train_pids as tp  # noqa: E402

GRIDS = {"DoubleLine": (8, 8, 7), "CigreMVGrid": (29, 30, 9)}   # meters, element classes, fault classes
L, PRE, N = 192, 32, 192


def macs(model, x):
    tot = [0]

    def conv(m, i, o):
        tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0]

    def lin(m, i, o):
        tot[0] += o.numel() * m.in_features

    def mha(m, i, o):
        T, d = i[0].shape[1], m.embed_dim
        tot[0] += 4 * T * d * d + 2 * T * T * d

    def gru(m, i, o):
        T, h = i[0].shape[1], m.hidden_size
        tot[0] += T * 3 * (m.input_size * h + h * h)

    hs = []
    for m in model.modules():
        f = {nn.Conv1d: conv, nn.Linear: lin, nn.MultiheadAttention: mha, nn.GRU: gru}.get(type(m))
        if f:
            hs.append(m.register_forward_hook(f))
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return tot[0]


def timed(fn, reps):
    with torch.no_grad():
        for _ in range(20):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    a = p.parse_args()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=UserWarning)
    torch.manual_seed(0)
    print("| grid | model | input | parameters | MMACs | CPU ms, network | CPU ms, front end + network |")
    print("|---|---|---|---|---|---|---|")
    for grid, (nm, ne, nf) in GRIDS.items():
        tp.configure({"ELEM": list(range(ne)), "FC": list(range(nf))})
        info = {"N": N, "onset": 256, "meters": [f"m{k}" for k in range(nm)], "pre_max": 64, "post_max": 384}
        ns = SimpleNamespace(L=L, pre=PRE, dec=1, type_feat="I_dI_V_dV", loc_feat="dI", jitter_tr=0, jitter_te=0)
        fe = tp.Frontend(info, ns, torch.device("cpu"))
        slab = torch.randn(1, 640, 6 * nm)
        t_fe = timed(lambda: fe(slab), a.reps)
        ct, cl = 12 * nm, 3 * nm
        rows = [("PIDS-Net", "front end", tb.PIDSTwoStream(ct, cl), ct + cl),
                ("Single stream (ablation)", "front end", tb.PIDSOneStream(ct), ct)]
        for m in ("cnn", "resnet", "tst", "gru", "mlp"):
            rows.append((m.upper(), "raw", tb.TRUNKS[m](6 * nm, L), 6 * nm))
            rows.append((m.upper(), "front end", tb.TRUNKS[m](ct, L), ct))
        for name, inp, trunk, cin in rows:
            net = tb.Net(trunk, ["pg", "el", "fc", "fl"]).eval()
            x = torch.randn(1, cin, L)
            n_par = sum(q.numel() for q in net.parameters())
            mm = macs(net, x) / 1e6
            t_net = timed(lambda: net(x), a.reps)
            t_all = t_net + (t_fe if inp == "front end" else 0.0)
            print(f"| {grid} | {name} | {inp} | {n_par:,d} | {mm:.2f} | {t_net:.2f} | {t_all:.2f} |")
        print(f"| {grid} | (front end alone) | | 0 | - | - | {t_fe:.2f} |")
    print(f"\n(one decision window = {L} samples x all line-end meters; one CPU thread; "
          f"torch {torch.__version__})")


if __name__ == "__main__":
    main()
