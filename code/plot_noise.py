r"""Fig. 2 of the paper: short-circuit location error against test SNR, PIDS-Net vs the two-ended
impedance locator (CPU only; needs matplotlib).

  python code\plot_noise.py notes fig_noise_impedance.pdf

Reads the noise-sweep sections of notes\final.txt (summarize.py) and table B of
notes\impedance_<grid>.txt (impedance_fl.py).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402


def rd(p):
    b = Path(p).read_bytes()
    return b.decode("utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8-sig")


def pids_sweep(txt, grid):
    out, on = {}, False
    for line in txt.splitlines():
        if line.startswith("## "):
            on = line.startswith(f"## Noise sweep ({grid})") and "loc dI]" in line and line.rstrip().endswith("official test")
            continue
        if on and line.startswith("| ") and "dB" in line or (on and line.startswith("| none")):
            c = [x.strip() for x in line.strip("|").split("|")]
            out[c[0].replace(" dB", "")] = float(c[4].split("+-")[0])
    return out


def imp_sweep(txt):
    out, on = {}, False
    for line in txt.splitlines():
        if line.startswith("## "):
            on = line.startswith("## B.")
            continue
        if on and line.startswith("| official / test"):
            c = [x.strip() for x in line.strip("|").split("|")]
            out[c[1]] = [float(v) for v in c[2:8]]
    return out


def main(notes="notes", out="fig_noise_impedance.pdf"):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "pdf.fonttype": 42})
    final = rd(Path(notes) / "final.txt")
    x = ["20", "30", "40", "50", "60", "none"]
    grids = [("DoubleLine", "DoubleLine (110 kV)", (0.03, 8)), ("CigreMVGrid", "CIGR\u00c9 MV (20 kV)", (5, 30))]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, (g, title, ylim) in zip(axs, grids):
        p = pids_sweep(final, g)
        imp = imp_sweep(rd(Path(notes) / f"impedance_{g}.txt"))
        series = [([p[k] for k in x], "PIDS-Net, 16.7 ms, line not given", "#257de0", "-", "o"),
                  (imp["decision"], "Impedance (two ends), 16.7 ms, true line", "#f47230", "--", "s"),
                  (imp["cycle2"], "Impedance (two ends), 40 ms, true line", "#00b894", ":", "^")]
        for y, lab, c, ls, mk in series:
            ax.plot(range(6), y, color=c, ls=ls, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.8, label=lab)
        ax.set_yscale("log"); ax.set_ylim(*ylim); ax.set_xticks(range(6)); ax.set_xticklabels(x)
        ax.set_xlabel("Test SNR (dB)"); ax.set_title(title, fontsize=8.5)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.5); ax.grid(True, which="minor", color="#f4f4f4", lw=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axs[0].set_ylabel("Location error (% of line length)")
    axs[1].yaxis.set_major_locator(FixedLocator([5, 10, 20, 30])); axs[1].yaxis.set_minor_formatter(NullFormatter())
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
