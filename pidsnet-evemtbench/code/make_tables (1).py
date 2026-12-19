r"""Build the paper's LaTeX tables from the result text files in notes\ (CPU only).

  python code\make_tables.py notes > notes\tables.tex

Reads final.txt (summarize.py), fuse.txt (fuse_eval.py), cost.txt (cost_table.py) and
impedance_DoubleLine.txt / impedance_CigreMVGrid.txt (impedance_fl.py). Needs \\usepackage{booktabs}.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

U = Path(sys.argv[1] if len(sys.argv) > 1 else "notes")
FINAL, FUSE, COST = U / "final.txt", U / "fuse.txt", U / "cost.txt"
IMP = {"DoubleLine": U / "impedance_DoubleLine.txt", "CigreMVGrid": U / "impedance_CigreMVGrid.txt"}
GRIDS = {"DoubleLine": "DoubleLine (110 kV)", "CigreMVGrid": "CIGR\\'E MV (20 kV)"}
COND = [("official", "test", "Official"), ("official", "benchmark", "Bench."), ("rf", "test", "$R_f$"),
        ("load", "test", "Load"), ("grnd", "test", "Ground.")]
MODELS = [("CNN", "raw"), ("CNN", "fe"), ("RESNET", "raw"), ("RESNET", "fe"), ("TST", "raw"), ("TST", "fe"),
          ("GRU", "raw"), ("GRU", "fe"), ("MLP", "raw"), ("MLP", "fe"), ("PIDS", "fe")]
NICE = {"CNN": "CNN", "RESNET": "ResNet", "TST": "TST", "GRU": "GRU", "MLP": "MLP", "PIDS": "\\textbf{PIDS-Net}"}


def rd(path):
    b = Path(path).read_bytes()
    return b.decode("utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8-sig")


def key(cfg):
    if cfg.startswith("Single-stream"):
        return ("SINGLE", "fe")
    if cfg.startswith("PIDS-Net"):
        return ("PIDS", "fe") if "loc dI]" in cfg else ("LOCI", "fe")
    m = re.match(r"(\w+) \((raw|PIDS front end)", cfg)
    return (m.group(1), "raw" if m.group(2) == "raw" else "fe")


def parse_md(path, head_re):
    rows, cur, cols = [], None, None
    for line in rd(path).splitlines():
        h = re.match(head_re, line)
        if h:
            cur, cols = h.groups(), None
            continue
        if line.startswith("## "):          # another kind of section (e.g. noise sweep): skip it
            cur, cols = None, None
            continue
        if cur and line.startswith("| configuration"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            continue
        if cur and cols and line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append((cur, dict(zip(cols, cells))))
    return rows


def num(s):
    s = s.replace("+-", "±")
    m = s.split("±")
    return float(m[0]), (float(m[1]) if len(m) > 1 else np.nan)


def load_final():
    out = {}
    for (grid, split, st), r in parse_md(FINAL, r"## (\w+): (\w+) split, (\w+) set"):
        k = key(r["configuration"])
        for c, v in r.items():
            if c not in ("configuration", "seeds"):
                out[(grid, split, st, k, c)] = num(v)
        out[(grid, split, st, k, "seeds")] = (int(r["seeds"]), np.nan)
    return out


F = load_final()


def fmt(v, best, lower, pm=False, nd=2):
    m, s = v
    t = f"{m:.{nd}f}"
    if pm and np.isfinite(s):
        t += f"$\\pm${s:.{nd}f}"
    return f"\\textbf{{{t}}}" if best else t


def column_table(metric, lower, caption, label, nd=2, grids=("DoubleLine", "CigreMVGrid")):
    ncol = len(COND) * len(grids)
    L = ["\\begin{table*}[t]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{ll" + "c" * ncol + "}", "\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{{len(COND)}}}{{c}}{{{GRIDS[g]}}}" for g in grids) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{3 + i * len(COND)}-{2 + (i + 1) * len(COND)}}}" for i in range(len(grids))),
         "Model & Input & " + " & ".join(c[2] for _ in grids for c in COND) + " \\\\", "\\midrule"]
    best = {}
    for g in grids:
        for sp, st, _ in COND:
            vals = [F[(g, sp, st, k, metric)][0] for k in MODELS if (g, sp, st, k, metric) in F]
            best[(g, sp, st)] = min(vals) if lower else max(vals)
    for k in MODELS:
        if k == ("PIDS", "fe"):
            L.append("\\midrule")
        cells = []
        for g in grids:
            for sp, st, _ in COND:
                v = F.get((g, sp, st, k, metric))
                cells.append("--" if v is None else fmt(v, abs(v[0] - best[(g, sp, st)]) < 1e-9, lower, nd=nd))
        inp = "front end" if k[1] == "fe" and k[0] != "PIDS" else ("raw" if k[1] == "raw" else "front end")
        L.append(f"{NICE[k[0]]} & {inp} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def classification_table():
    mets = [("SC type %", "SC type"), ("FC bal %", "FC bal."), ("Switching rec %", "Switch. rec."),
            ("Inc-vs-switch AUC %", "Inc. AUC")]
    grids = ("DoubleLine", "CigreMVGrid")
    L = ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
         "\\caption{Event classification on the official test set (\\%, 30 dB): short-circuit type, balanced fault-class accuracy, switching events recognised as non-faults, and threshold-free AUROC for incipient/high-impedance faults against switching. Bold: best.}",
         "\\label{tab:cls}", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{ll" + "c" * 8 + "}", "\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{GRIDS[g]}}}" for g in grids) + " \\\\",
         "\\cmidrule(lr){3-6} \\cmidrule(lr){7-10}",
         "Model & Input & " + " & ".join(m[1] for _ in grids for m in mets) + " \\\\", "\\midrule"]
    best = {(g, m): max(F[(g, "official", "test", k, m)][0] for k in MODELS) for g in grids for m, _ in mets}
    for k in MODELS:
        if k == ("PIDS", "fe"):
            L.append("\\midrule")
        cells = [fmt(F[(g, "official", "test", k, m)], abs(F[(g, "official", "test", k, m)][0] - best[(g, m)]) < 1e-9,
                     False, nd=1) for g in grids for m, _ in mets]
        L.append(f"{NICE[k[0]]} & {'raw' if k[1] == 'raw' else 'front end'} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def ablation_table():
    rows = [(("PIDS", "fe"), "PIDS-Net (location stream on $\\Delta I$)"),
            (("SINGLE", "fe"), "One stream (same size)"),
            (("LOCI", "fe"), "Location stream on $I$")]
    cols = [("DoubleLine", "official", "test", "SC loc err %", "DL off."), ("DoubleLine", "official", "benchmark", "SC loc err %", "DL bench."),
            ("DoubleLine", "rf", "test", "SC loc err %", "DL $R_f$"), ("CigreMVGrid", "official", "test", "SC loc err %", "MV off."),
            ("CigreMVGrid", "official", "benchmark", "SC loc err %", "MV bench."), ("CigreMVGrid", "rf", "test", "SC loc err %", "MV $R_f$"),
            ("CigreMVGrid", "official", "test", "SC element %", "MV off."), ("CigreMVGrid", "rf", "test", "SC element %", "MV $R_f$")]
    L = ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
         "\\caption{Ablation (3 seeds, mean $\\pm$ std, 30 dB). Left: short-circuit location error (\\% of line length); right: faulted-element accuracy on CIGR\\'E MV (\\%, 29 elements). DL: DoubleLine; MV: CIGR\\'E MV.}",
         "\\label{tab:ablation}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         " & \\multicolumn{6}{c}{Location error (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Element acc. (\\%) $\\uparrow$} \\\\",
         "\\cmidrule(lr){2-7} \\cmidrule(lr){8-9}", "Variant & " + " & ".join(c[4] for c in cols) + " \\\\", "\\midrule"]
    for k, name in rows:
        cells = []
        for g, sp, st, m, _ in cols:
            lower = "loc" in m
            vals = [F[(g, sp, st, kk, m)][0] for kk, _ in rows]
            b = min(vals) if lower else max(vals)
            v = F[(g, sp, st, k, m)]
            cells.append(fmt(v, abs(v[0] - b) < 1e-9, lower, pm=True, nd=1 if "element" in m else 2))
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def fuse_table():
    rows = parse_md(FUSE, r"## (\w+): (\w+) split, (\w+) set")
    D = {}
    for (g, sp, st), r in rows:
        D[(g, sp, st, key(r["configuration"]))] = r
    show = [(("PIDS", "fe"), "\\textbf{PIDS-Net}"), (("SINGLE", "fe"), "One stream (ablation)"),
            (("TST", "fe"), "TST, front end"), (("RESNET", "fe"), "ResNet, front end"), (("CNN", "fe"), "CNN, front end"),
            (("TST", "raw"), "TST, raw"), (("RESNET", "raw"), "ResNet, raw")]
    arrow = lambda s: s.replace(" -> ", "$\\to$")
    L = ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
         "\\caption{Type--location consistency check on the $R_f$-shift test sets (\\%, 30 dB): an event is declared a fault when the type head or the location head says so. Each cell: type head alone $\\to$ with the check. Mean over seeds.}",
         "\\label{tab:consistency}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{3}{c}{DoubleLine, $R_f$ shift} & \\multicolumn{3}{c}{CIGR\\'E MV, $R_f$ shift} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
         "Model & SC detected & SC type & False alarms & SC detected & SC type & False alarms \\\\", "\\midrule"]
    for k, name in show:
        cells = []
        for g in ("DoubleLine", "CigreMVGrid"):
            r = D.get((g, "rf", "test", k))
            cells += ["--"] * 3 if r is None else [arrow(r["SC detected %"]), arrow(r["SC type %"]), arrow(r["Switching false alarm %"])]
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def impedance_table():
    def grab(path):
        txt = rd(path).splitlines()
        A, C, Dd = {}, {}, {}
        sec = None
        for line in txt:
            if line.startswith("## "):
                sec = line[3]
                continue
            if not line.startswith("| ") or line.startswith("|---") or line.startswith("| set") or line.startswith("| kind"):
                continue
            c = [x.strip() for x in line.strip("|").split("|")]
            if sec == "A":
                A[(c[0], c[1], c[2])] = [float(x.split()[0]) for x in c[4:8]]
            elif sec == "C":
                C[(c[0], c[1])] = [float(x) for x in c[2:]]
            elif sec == "D":
                Dd[c[0]] = [float(x) for x in (c[2], c[3], c[4], c[5])]
        return A, C, Dd
    sets = [("official / test", "Official"), ("official / benchmark", "Bench."), ("rf / test", "$R_f$")]
    G = {g: grab(p) for g, p in IMP.items()}
    rows = []
    for name, f in [
        ("One end, true line, +16.7 ms", lambda A, C, D, s: A[(s, "30 dB", "one-terminal")][0]),
        ("One end, true line, +40 ms", lambda A, C, D, s: A[(s, "30 dB", "one-terminal")][3]),
        ("Two ends, true line, +16.7 ms", lambda A, C, D, s: A[(s, "30 dB", "two-terminal")][0]),
        ("Two ends, true line, +20 ms", lambda A, C, D, s: A[(s, "30 dB", "two-terminal")][2]),
        ("Two ends, true line, +40 ms", lambda A, C, D, s: A[(s, "30 dB", "two-terminal")][3]),
        ("\\quad same, $Z_L$ $-5$\\,\\%", lambda A, C, D, s: C[(s, "cycle2")][1]),
        ("\\quad same, $Z_L$ $+5$\\,\\%", lambda A, C, D, s: C[(s, "cycle2")][3]),
        ("\\textbf{PIDS-Net}, no line given, +16.7 ms", lambda A, C, D, s: D[s][0]),
        ("PIDS-Net element $\\to$ two ends, +40 ms", lambda A, C, D, s: D[s][3]),
    ]:
        rows.append((name, [f(*G[g], s) for g in IMP for s, _ in sets]))
    L = ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
         "\\caption{Short-circuit location error (\\% of line length, 30 dB) of the conventional impedance-based locator (EvEMTBench reference implementation; given the true faulted line and its parameters) and of PIDS-Net (given neither), by the time after fault onset at which the estimate is formed. $Z_L$: line impedance used by the locator.}",
         "\\label{tab:impedance}", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{3}{c}{DoubleLine (110 kV)} & \\multicolumn{3}{c}{CIGR\\'E MV (20 kV)} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
         "Locator & " + " & ".join(s[1] for _ in IMP for s in sets) + " \\\\", "\\midrule"]
    for i, (name, v) in enumerate(rows):
        if i in (2, 7):
            L.append("\\midrule")
        L.append(f"{name} & " + " & ".join(f"{x:.2f}" for x in v) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def cost_table():
    rows = {}
    for line in rd(COST).splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 7 and c[0] in GRIDS and c[3] != "0":
            rows[(c[0], c[1], c[2])] = c[3:]
    order = [("PIDS-Net", "front end")] + [(m, i) for m in ("CNN", "RESNET", "TST", "GRU", "MLP") for i in ("raw", "front end")]
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize",
         "\\caption{Cost per decision window: parameters (k), multiply--accumulates (M) and single-thread CPU time including the front end (ms; PyTorch, batch 1).}",
         "\\label{tab:cost}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llcccccc}", "\\toprule",
         " & & \\multicolumn{3}{c}{DoubleLine} & \\multicolumn{3}{c}{CIGR\\'E MV} \\\\",
         "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}", "Model & Input & k & M & ms & k & M & ms \\\\", "\\midrule"]
    for m, i in order:
        cells = []
        for g in GRIDS:
            r = rows[(g, m, i)]
            cells += [f"{int(r[0].replace(',', '')) / 1e3:,.0f}", f"{float(r[1]):.1f}", f"{float(r[3]):.1f}"]
        nm = "\\textbf{PIDS-Net}" if m == "PIDS-Net" else NICE[m]
        L.append(f"{nm} & {i} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)



def trigger_table():
    """SC location error against trigger (onset) error, from the 'Trigger error' sections of final.txt."""
    D, cur, cols = {}, None, None
    for line in rd(FINAL).splitlines():
        m = re.match(r"## Trigger error \((\w+)\): official test", line)
        if m:
            cur, cols = m.group(1), None
            continue
        if line.startswith("## "):
            cur = None
            continue
        if cur and line.startswith("| configuration"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            continue
        if cur and cols and line.startswith("| ") and not line.startswith("|---"):
            r = dict(zip(cols, [c.strip() for c in line.strip("|").split("|")]))
            j = 0 if r["trigger error"] == "0" else int(re.search(r"\((\d+) samples\)", r["trigger error"]).group(1))
            D[(cur, key(r["configuration"]), j)] = num(r["SC loc err %"])
    if not D:
        return None
    grids = [g for g in ("DoubleLine", "CigreMVGrid") if any(k[0] == g for k in D)]
    js = sorted({k[2] for k in D})
    rows = [k for k in [("PIDS", "fe"), ("CNN", "fe"), ("RESNET", "fe"), ("TST", "fe"), ("CNN", "raw"), ("RESNET", "raw"), ("TST", "raw")]
            if any((g, k, 0) in D for g in grids)]
    jl = lambda j: "0" if j == 0 else f"$\\pm${j / 9.6:.1f}"
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize",
         "\\caption{Short-circuit location error (\\% of line length, official test sets, 30 dB) when the window is anchored with a trigger error drawn uniformly within $\\pm$ the given value (ms). All models were trained with exact onsets.}",
         "\\label{tab:trigger}", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{ll" + "c" * (len(js) * len(grids)) + "}", "\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{{len(js)}}}{{c}}{{{'DoubleLine' if g == 'DoubleLine' else 'CIGR' + chr(92) + chr(39) + 'E MV'}}}" for g in grids) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{3 + i * len(js)}-{2 + (i + 1) * len(js)}}}" for i in range(len(grids))),
         "Model & Input & " + " & ".join(jl(j) for _ in grids for j in js) + " \\\\", "\\midrule"]
    best = {(g, j): min(D[(g, k, j)][0] for k in rows if (g, k, j) in D) for g in grids for j in js if any((g, k, j) in D for k in rows)}
    for k in rows:
        cells = []
        for g in grids:
            for j in js:
                v = D.get((g, k, j))
                cells.append("--" if v is None else fmt(v, abs(v[0] - best[(g, j)]) < 1e-9, True))
        L.append(f"{NICE[k[0]]} & {'raw' if k[1] == 'raw' else 'front end'} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)

TABLES = {
    "loc": column_table("SC loc err %", True,
                        "Short-circuit location error (\\% of line length, 30 dB test noise) on the official test set, the EvEMTBench benchmark set and the three shift tests ($R_f$, load, grounding). Front end: the parameter-free PIDS front end in place of the raw input. Mean over 3 seeds (PIDS-Net and front-end CNN/ResNet/TST) or 1 seed. Bold: best.",
                        "tab:loc"),
    "elem": column_table("SC element %", False,
                         "Faulted-element accuracy for short circuits (\\%, 30 dB): DoubleLine 7 elements, CIGR\\'E MV 29 elements. Same runs as Table~\\ref{tab:loc}. Bold: best.",
                         "tab:elem", nd=1),
    "cls": classification_table(), "ablation": ablation_table(), "consistency": fuse_table(),
    "impedance": impedance_table(), "cost": cost_table(), "trigger": trigger_table()}
print("% Tables generated by make_tables.py. Requires \\usepackage{booktabs}.\n")
for v in TABLES.values():
    if v:
        print(v + "\n")
