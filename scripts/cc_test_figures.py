"""Figure-only replot of the classical-comparison test figures (DECISIONS.md D89).

Reads ONLY results/classical_compare/test.json (no images, no outputs/, no re-analysis) and redraws:
  figures/cc_test_agreement_vs_cost_v2.{png,pdf}   agreement vs extra qubits per payload bit, gamma = 0.12, all 21 schemes
  figures/cc_test_agreement_vs_gamma_v2.{png,pdf}  agreement vs gamma, six schemes
Both: DenseNet-121 (evaluator 0), all images, class-balanced agreement, 95% CI. The original figures are kept.

Changes from the originals are styling only:
  - cost figure: no text beside points. Colour = code family, marker shape = uniform vs importance source, legend below;
  - gamma figure: selective quantum Grad-CAM and uniform quantum get clearly different colours (and dashed vs solid).
Before saving, every plotted point and CI end is read back from the matplotlib artists and asserted equal (exactly)
to the value in test.json.

Usage: python scripts/cc_test_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "classical_compare" / "test.json"
FIG = ROOT / "figures"
G = 0.12
DATASETS = ["pneumoniamnist", "brisc3", "rsna"]
DSN = {"pneumoniamnist": "PneumoniaMNIST", "brisc3": "BRISC (3-class)", "rsna": "RSNA Pneumonia"}

# Scheme keys and names as in scripts/classical_compare_test.py (TEST_PLAN.md 1a).
SOURCES = ("gradcam", "fixedmap", "variance", "shuffle")
SRC_NAME = {"gradcam": "Grad-CAM", "fixedmap": "fixed map", "variance": "variance", "shuffle": "shuffle"}
TABLE_ORDER = (["none", "full"] + [f"quantum/{s}@0.25" for s in SOURCES]
               + ["rep3/uniform", "rep5/uniform", "bch163/uniform", "bch131/uniform", "bch115/uniform"]
               + [f"bch131/{s}@eq163" for s in SOURCES] + [f"rep3/{s}@1.0" for s in SOURCES]
               + [f"rep5/{s}@2.0" for s in ("gradcam", "fixedmap")])
assert len(TABLE_ORDER) == 21


def display(s):
    fixed = {"none": "No protection", "full": "Uniform quantum", "rep3/uniform": "Uniform rep-3",
             "rep5/uniform": "Uniform rep-5", "bch163/uniform": "Uniform BCH(255,163)",
             "bch131/uniform": "Uniform BCH(255,131)", "bch115/uniform": "Uniform BCH(255,115)"}
    if s in fixed:
        return fixed[s]
    fam, rest = s.split("/")
    src = SRC_NAME[rest.split("@")[0]]
    return {"quantum": f"Selective quantum, {src}", "bch131": f"Selective BCH(255,131), {src}",
            "rep3": f"Selective rep-3, {src}", "rep5": f"Selective rep-5, {src}"}[fam]


# Colour = code family (fixed categorical order of the reference palette; neutral grey for no protection).
GREY = "#555555"
FAMILY = {"quantum": ("Quantum code", "#257de0"), "rep3": ("Repetition-3", "#f47230"),
          "bch163": ("BCH(255,163)", "#00b894"), "rep5": ("Repetition-5", "#f2a600"),
          "bch131": ("BCH(255,131)", "#008a17"), "bch115": ("BCH(255,115)", "#6a4ce2")}
# Marker = uniform (filled circle) or importance source of a selective scheme (open shape).
SHAPE = {"uniform": ("Uniform (filled circle)", "o"), "gradcam": ("Selective, Grad-CAM", "^"),
         "fixedmap": ("Selective, fixed map", "v"), "variance": ("Selective, variance", "D"),
         "shuffle": ("Selective, shuffle", "s")}


def family(s):
    if s == "none":
        return None
    if s == "full":
        return "quantum"
    return s.split("/")[0]


def source(s):
    if s in ("none", "full") or s.endswith("/uniform"):
        return "uniform"
    return s.split("/")[1].split("@")[0]


def ev(r):
    return r["evaluators"]["0"]["all"]["results"]


def check_errorbar(cont, x, e, what):
    """Read the data point and the CI segment back from an errorbar container; assert exact equality."""
    line = cont.lines[0]
    assert list(line.get_xdata()) == [x] and list(line.get_ydata()) == [e["value"]], what
    (seg,) = cont.lines[2][0].get_segments()
    (x0, lo), (x1, hi) = seg
    assert x0 == x1 == x and lo == e["ci95_low"] and hi == e["ci95_high"], what


def cost_figure(res):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    n_checked = 0
    for ax, ds in zip(axes, DATASETS):
        r = res[ds]
        E = ev(r)
        for s in TABLE_ORDER:
            e = E[f"gamma={G}/{s}"]
            x = r["cost"][s]["extra_per_payload_bit_mean"]
            fam, src = family(s), source(s)
            col = GREY if fam is None else FAMILY[fam][1]
            uni = src == "uniform"
            cont = ax.errorbar(x, e["value"], yerr=[[e["value"] - e["ci95_low"]], [e["ci95_high"] - e["value"]]],
                               fmt=SHAPE[src][1], ms=7 if uni else 6.5, color=col, mfc=col if uni else "white",
                               mec=col, mew=1.4, capsize=2.5, elinewidth=1, zorder=3 if uni else 2)
            # errorbar stores y - err and y + err; restore the exact json ends for the drawn segment
            cont.lines[2][0].set_segments([[(x, e["ci95_low"]), (x, e["ci95_high"])]])
            check_errorbar(cont, x, e, f"{ds} {s}")
            n_checked += 1
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xlim(-0.1, 16)
        ax.set_xlabel("Extra qubits per payload bit (mean)")
        ax.set_title(f"{DSN[ds]}, γ = {G}")
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Class-balanced agreement (DenseNet-121)")
    fam_h = [Line2D([], [], ls="", marker="o", ms=7, color=GREY, label="No protection")] + \
            [Line2D([], [], ls="", marker="o", ms=7, color=c, label=n) for n, c in FAMILY.values()]
    shp_h = [Line2D([], [], ls="", marker=m, ms=7, color="#333333", mfc="#333333" if k == "uniform" else "white",
                    label=n) for k, (n, m) in SHAPE.items()]
    leg1 = fig.legend(handles=fam_h, title="Colour: code", loc="lower center", ncol=7, fontsize=9, title_fontsize=9,
                      bbox_to_anchor=(0.5, 0.075), frameon=False)
    fig.add_artist(leg1)
    fig.legend(handles=shp_h, title="Marker: uniform or importance source (selective)", loc="lower center", ncol=5,
               fontsize=9, title_fontsize=9, bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.suptitle("Selective quantum: ρ = 0.25. Selective BCH(255,131): same cost as uniform BCH(255,163). "
                 "Selective rep-3 / rep-5: 1.0 / 2.0 extra qubits per bit. Bars: 95% CI.", fontsize=9)
    fig.tight_layout(rect=(0, 0.2, 1, 0.96))
    assert n_checked == 63
    return fig, n_checked


SIX = [("none", GREY, "-"), ("quantum/gradcam@0.25", "#6a4ce2", "--"), ("rep3/uniform", "#f47230", "-"),
       ("bch163/uniform", "#00b894", "-"), ("bch131/uniform", "#008a17", "-"), ("full", "#257de0", "-")]
MARK = {"none": "o", "quantum/gradcam@0.25": "^", "rep3/uniform": "s", "bch163/uniform": "D",
        "bch131/uniform": "v", "full": "o"}


def gamma_figure(res):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    n_checked = 0
    for ax, ds in zip(axes, DATASETS):
        r = res[ds]
        E = ev(r)
        g = r["gammas"]
        for s, col, ls in SIX:
            v = [E[f"gamma={x}/{s}"] for x in g]
            (ln,) = ax.plot(g, [e["value"] for e in v], marker=MARK[s], ms=5, lw=1.8, ls=ls, color=col,
                            mfc="white" if s.startswith("quantum") else col, mec=col,
                            label=display(s) + (" (ρ = 0.25)" if s.startswith("quantum") else ""))
            pc = ax.fill_between(g, [e["ci95_low"] for e in v], [e["ci95_high"] for e in v], alpha=0.15,
                                 color=col, lw=0)
            # read back: line points and every CI end from the polygon vertices
            assert list(ln.get_xdata()) == g and list(ln.get_ydata()) == [e["value"] for e in v], f"{ds} {s}"
            verts = {(float(a), float(b)) for a, b in pc.get_paths()[0].vertices}
            for x, e in zip(g, v):
                assert (x, e["ci95_low"]) in verts and (x, e["ci95_high"]) in verts, f"{ds} {s} γ={x}"
                n_checked += 1
        ax.set_xlabel("γ (amplitude damping)")
        ax.set_title(DSN[ds])
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Class-balanced agreement (DenseNet-121)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Shaded bands: 95% CI", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    assert n_checked == 3 * 6 * 8
    return fig, n_checked


def main():
    res = json.loads(SRC.read_text())["results"]
    assert list(res) == DATASETS
    for name, (fig, n) in {"cc_test_agreement_vs_cost_v2": cost_figure(res),
                           "cc_test_agreement_vs_gamma_v2": gamma_figure(res)}.items():
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"{name}: {n} plotted points with CI asserted equal to test.json; wrote png and pdf")


if __name__ == "__main__":
    main()
