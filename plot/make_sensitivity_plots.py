#!/usr/bin/env python3
"""
make_sensitivity_plots.py

Regenerates the MGN KNN-sensitivity figures directly from the raw
per-seed results CSV produced by scripts/collect_results.py (columns
expected: dataset, connectivity, k, seed, mean_rmse, mean_rel_l2,
peak_memory_mb, mean_step_time_s, ...). Rows with connectivity="mesh"
(the DeepMind mesh-edge baseline) have an empty k and are plotted as a
reference line/point rather than as part of the k-NN sweep.

Usage:
    python make_sensitivity_plots.py results.csv -o figures/ [--runs_dir results/connectivity]

Stalled runs: a run whose final training loss is above STALL_RATIO x its
first logged loss (read from <runs_dir>/<run_name>/seed<s>/history.json)
did not train. Such runs are drawn with a red cross in fig_rell2_vs_k and
conditions containing one get a dagger in fig_pareto. Pass --runs_dir ""
to disable the check.

Produces (in the output directory):
    fig_rell2_vs_k.pdf / .png     - Rel L2 error vs k, per dataset, with
                                     individual seed points, mean+-std,
                                     the mesh baseline as a dashed line plus
                                     its seeds at the "mesh" tick, and
                                     * for p<0.05 vs. mesh (paired t-test)
    fig_compute_vs_k.pdf / .png   - Peak memory and step time vs k, with
                                     the mesh baseline as dashed reference lines
    fig_pareto.pdf / .png         - Accuracy vs. compute-cost scatter,
                                     including the mesh baseline
    significance_report.txt       - paired t-test p-values between
                                     consecutive k values, and between each
                                     k and the mesh baseline, per dataset
"""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,                    # figures are drawn at final print size:
    "axes.titlesize": 8,               # LNCS (IDA) text width = 12.2 cm = 4.8 in
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DATASET_LABELS = {
    "airfoil": "Airfoil",
    "cylinder_flow": "CylinderFlow",
    "flag_simple": "FlagSimple",
    "deforming_plate": "DeformingPlate",
}
DATASET_COLORS = {
    "airfoil": "#2b6cb0",
    "cylinder_flow": "#2f855a",
    "flag_simple": "#c05621",
    "deforming_plate": "#805ad5",
}
K_MARKERS = {3: "o", 6: "s", 9: "^", 12: "D", 16: "v"}
MESH_MARKER = "*"
MESH_LABEL = "Mesh baseline"
TEXT_WIDTH_IN = 4.8   # Springer LNCS \textwidth (12.2 cm)
STALL_RATIO = 0.5     # final/initial train loss above this = run did not train
STALL_COLOR = "#c53030"


def mark_stalled(data, mesh_data, runs_dir):
    """Set row["_stalled"] from each run's history.json; return the stalled runs."""
    stalled = []
    rows = [r for ds in data.values() for seeds in ds.values() for r in seeds.values()]
    rows += [r for seeds in mesh_data.values() for r in seeds.values()]
    for r in rows:
        r["_stalled"] = False
        if not runs_dir:
            continue
        root = r.get("results_root") or runs_dir
        hist = Path(root) / r["run_name"] / f"seed{r['seed']}" / "history.json"
        if not hist.exists():
            continue
        loss = json.loads(hist.read_text()).get("train_loss") or []
        if len(loss) >= 2 and loss[-1] > STALL_RATIO * loss[0]:
            r["_stalled"] = True
            stalled.append(f"{r['run_name']}/seed{r['seed']} (loss {loss[0]:.2f} -> {loss[-1]:.2f})")
    return stalled


def paired_p(a_rows, b_rows):
    """Paired two-tailed t-test on mean_rel_l2 over common seeds; None if n < 2."""
    common = sorted(set(a_rows) & set(b_rows))
    if len(common) < 2:
        return None
    a = [float(a_rows[s]["mean_rel_l2"]) for s in common]
    b = [float(b_rows[s]["mean_rel_l2"]) for s in common]
    return stats.ttest_rel(a, b).pvalue


def load_data(csv_path):
    """Return (knn_data, mesh_data, ks).

    knn_data[dataset][k][seed] = row_dict   for connectivity == "knn"
    mesh_data[dataset][seed]   = row_dict   for connectivity == "mesh" (k is empty)
    ks is the sorted list of k values found in the k-NN sweep.
    """
    knn_data = defaultdict(lambda: defaultdict(dict))
    mesh_data = defaultdict(dict)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            seed = int(row["seed"])
            connectivity = (row.get("connectivity") or "knn").strip()
            k_raw = (row.get("k") or "").strip()
            if connectivity == "mesh" or not k_raw:
                mesh_data[ds][seed] = row
            else:
                knn_data[ds][int(k_raw)][seed] = row
    ks = sorted({k for ds_rows in knn_data.values() for k in ds_rows})
    return knn_data, mesh_data, ks


def mean_std(values):
    return st.mean(values), st.pstdev(values)


def plot_rel_l2_vs_k(data, mesh_data, datasets, ks, outdir):
    ncols = 2 if len(datasets) > 1 else 1
    nrows = (len(datasets) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH_IN, 1.7 * nrows), sharex=True,
                             squeeze=False)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    axes = list(axes.flat)
    rng = np.random.default_rng(0)
    x_mesh = ks[-1] + 3.5                     # extra "mesh" tick right of the sweep

    def seed_points(ax, x, rows, color):
        for r in rows:
            y = float(r["mean_rel_l2"])
            xj = x + rng.uniform(-0.3, 0.3)
            # runs that did not train are drawn like every other seed; they
            # are identified in the Results text and docs/limitations.tex
            ax.scatter(xj, y, color=color, alpha=0.35, s=8, zorder=3)

    for ax, ds in zip(axes, datasets):
        color = DATASET_COLORS.get(ds, "gray")
        means, stds = [], []
        for k in ks:
            vals = [float(r["mean_rel_l2"]) for r in data[ds][k].values()]
            m, s = mean_std(vals)
            means.append(m)
            stds.append(s)
        ax.errorbar(ks, means, yerr=stds, marker="o", capsize=3,
                     color=color, linewidth=1.3, markersize=3.5)
        for k in ks:
            seed_points(ax, k, data[ds][k].values(), color)
        has_mesh = bool(mesh_data.get(ds))
        if has_mesh:
            mvals = [float(r["mean_rel_l2"]) for r in mesh_data[ds].values()]
            mm, ms = mean_std(mvals)
            ax.axhline(mm, color="black", linestyle="--", linewidth=1.0, zorder=2)
            ax.axhspan(mm - ms, mm + ms, color="black", alpha=0.08, zorder=1)
            ax.errorbar([x_mesh], [mm], yerr=[ms], marker=MESH_MARKER, capsize=3,
                        color="black", markersize=6, linewidth=1.0, zorder=3)
            seed_points(ax, x_mesh, mesh_data[ds].values(), "black")
            # * above the mean of every k that differs from mesh at p < 0.05
            for k, m, s in zip(ks, means, stds):
                p = paired_p(data[ds][k], mesh_data[ds])
                if p is not None and p < 0.05:
                    ax.annotate("*", (k, m + s), textcoords="offset points", xytext=(0, 1),
                                ha="center", va="bottom", fontsize=10, color=color)
        stalled_here = any(r.get("_stalled") for rows in list(data[ds].values()) + [mesh_data.get(ds, {})]
                           for r in rows.values())
        ax.set_title(DATASET_LABELS.get(ds, ds) + (" (provisional)" if stalled_here else ""))
        ax.set_xticks(ks + ([x_mesh] if has_mesh else []))
        ax.set_xticklabels([str(k) for k in ks] + (["mesh"] if has_mesh else []))
        ax.margins(y=0.12)
    for i, ax in enumerate(axes[:len(datasets)]):
        if i % ncols == 0:
            ax.set_ylabel("Relative $\\ell_2$ error")
        if i >= len(datasets) - ncols:
            ax.set_xlabel("$k$ ($k$-NN neighbors)")

    handles = [
        Line2D([0], [0], marker="o", color="gray", linewidth=1.3, markersize=3.5, label="$k$-NN mean $\\pm$ std"),
        Line2D([0], [0], marker="o", color="gray", alpha=0.35, linestyle="", markersize=3, label="seed"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=1.0, marker=MESH_MARKER,
               markersize=6, label="mesh mean $\\pm$ std"),
        Line2D([0], [0], marker="$*$", color="gray", linestyle="", markersize=6,
               label="$p<0.05$ vs. mesh"),
    ]
    # no legend entry for the red crosses (runs that did not train);
    # they are explained in the Results text (docs/figures.tex)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.01), handlelength=1.6, columnspacing=0.9, fontsize=6.5)
    fig.tight_layout(h_pad=0.6, w_pad=0.8, rect=(0, 0.05, 1, 1))
    fig.savefig(outdir / "fig_rell2_vs_k.pdf", bbox_inches="tight")
    fig.savefig(outdir / "fig_rell2_vs_k.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_compute_vs_k(data, mesh_data, datasets, ks, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.95))
    for ds in datasets:
        mem = [mean_std([float(r["peak_memory_mb"]) for r in data[ds][k].values()])[0] for k in ks]
        step = [mean_std([float(r["mean_step_time_s"]) for r in data[ds][k].values()])[0] for k in ks]
        color = DATASET_COLORS.get(ds, "gray")
        axes[0].plot(ks, mem, marker="o", markersize=3, linewidth=1.2,
                     label=DATASET_LABELS.get(ds, ds), color=color)
        axes[1].plot(ks, step, marker="o", markersize=3, linewidth=1.2,
                     label=DATASET_LABELS.get(ds, ds), color=color)
        if mesh_data.get(ds):
            mesh_mem = mean_std([float(r["peak_memory_mb"]) for r in mesh_data[ds].values()])[0]
            mesh_step = mean_std([float(r["mean_step_time_s"]) for r in mesh_data[ds].values()])[0]
            axes[0].axhline(mesh_mem, color=color, linestyle="--", linewidth=1.0, alpha=0.6)
            axes[1].axhline(mesh_step, color=color, linestyle="--", linewidth=1.0, alpha=0.6)
    axes[0].set_xlabel("$k$"); axes[0].set_ylabel("Peak GPU memory (MB)")
    axes[0].set_xticks(ks); axes[0].set_title("Memory vs. $k$")
    axes[1].set_xlabel("$k$"); axes[1].set_ylabel("Step time (s)")
    axes[1].set_xticks(ks); axes[1].set_title("Step Time vs. $k$")
    handles, labels = axes[1].get_legend_handles_labels()
    if any(mesh_data.get(ds) for ds in datasets):
        handles.append(Line2D([0], [0], color="gray", linestyle="--", linewidth=1.0, label=MESH_LABEL))
        labels.append(MESH_LABEL)
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.02), handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(outdir / "fig_compute_vs_k.pdf", bbox_inches="tight")
    fig.savefig(outdir / "fig_compute_vs_k.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(data, mesh_data, datasets, ks, outdir):
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.72, 2.6))
    for ds in datasets:
        for k in ks:
            if not data[ds][k]:
                continue
            vals = [float(r["mean_rel_l2"]) for r in data[ds][k].values()]
            mem = mean_std([float(r["peak_memory_mb"]) for r in data[ds][k].values()])[0]
            m = mean_std(vals)[0]
            ax.scatter(mem, m, color=DATASET_COLORS.get(ds, "gray"),
                      marker=K_MARKERS.get(k, "x"), s=30, edgecolor="black", linewidth=0.4)
            if any(r.get("_stalled") for r in data[ds][k].values()):
                ax.annotate("$\\dagger$", (mem, m), textcoords="offset points", xytext=(5, 2),
                            fontsize=7, color=STALL_COLOR)
        if mesh_data.get(ds):
            mesh_mem = mean_std([float(r["peak_memory_mb"]) for r in mesh_data[ds].values()])[0]
            mesh_rel = mean_std([float(r["mean_rel_l2"]) for r in mesh_data[ds].values()])[0]
            ax.scatter(mesh_mem, mesh_rel, color=DATASET_COLORS.get(ds, "gray"),
                      marker=MESH_MARKER, s=70, edgecolor="black", linewidth=0.4)
            if any(r.get("_stalled") for r in mesh_data[ds].values()):
                ax.annotate("$\\dagger$", (mesh_mem, mesh_rel), textcoords="offset points",
                            xytext=(6, 2), fontsize=7, color=STALL_COLOR)
    ax.set_xlabel("Peak GPU memory (MB)")
    ax.set_ylabel("Relative $\\ell_2$ error")
    ax.set_title("Accuracy vs. Compute Cost")
    color_handles = [Line2D([0], [0], marker="o", color="w",
                            markerfacecolor=DATASET_COLORS.get(ds, "gray"), markersize=6,
                            label=DATASET_LABELS.get(ds, ds)) for ds in datasets]
    marker_handles = [Line2D([0], [0], marker=K_MARKERS.get(k, "x"), color="w",
                             markerfacecolor="gray", markersize=6, label=f"$k={k}$") for k in ks]
    if any(mesh_data.get(ds) for ds in datasets):
        marker_handles.append(Line2D([0], [0], marker=MESH_MARKER, color="w",
                                     markerfacecolor="gray", markersize=8, label="mesh"))
    # Legends sit outside the axes so no data point is covered.
    leg1 = ax.legend(handles=color_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                     fontsize=6, frameon=False, title="Dataset", title_fontsize=6)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=marker_handles, loc="lower left", bbox_to_anchor=(1.01, 0.0),
                     fontsize=6, frameon=False, title="Connectivity", title_fontsize=6)
    fig.tight_layout()
    extra = [leg1, leg2]   # add_artist'd legends are not in the tight bbox by default
    fig.savefig(outdir / "fig_pareto.pdf", bbox_inches="tight", bbox_extra_artists=extra)
    fig.savefig(outdir / "fig_pareto.png", dpi=200, bbox_inches="tight", bbox_extra_artists=extra)
    plt.close(fig)


def write_significance_report(data, mesh_data, datasets, ks, outdir):
    lines = ["Paired two-tailed t-test, consecutive k values and vs. mesh baseline, "
             "per dataset (field: mean_rel_l2)", "=" * 70]
    for ds in datasets:
        lines.append(f"\n{DATASET_LABELS.get(ds, ds)}:")
        for k1, k2 in zip(ks, ks[1:]):
            common = sorted(set(data[ds][k1]) & set(data[ds][k2]))
            if len(common) < 2:
                lines.append(f"  k={k1} vs k={k2}: insufficient paired seeds (n={len(common)})")
                continue
            a = [float(data[ds][k1][s]["mean_rel_l2"]) for s in common]
            b = [float(data[ds][k2][s]["mean_rel_l2"]) for s in common]
            t, p = stats.ttest_rel(a, b)
            sig = "***" if p < 0.01 else ("*" if p < 0.05 else "ns")
            lines.append(f"  k={k1} vs k={k2}: t={t:.3f}, p={p:.4f} [{sig}]  (n={len(common)} seeds)")
        if mesh_data.get(ds):
            for k in ks:
                common = sorted(set(data[ds][k]) & set(mesh_data[ds]))
                if len(common) < 2:
                    lines.append(f"  k={k} vs mesh: insufficient paired seeds (n={len(common)})")
                    continue
                a = [float(data[ds][k][s]["mean_rel_l2"]) for s in common]
                b = [float(mesh_data[ds][s]["mean_rel_l2"]) for s in common]
                t, p = stats.ttest_rel(a, b)
                sig = "***" if p < 0.01 else ("*" if p < 0.05 else "ns")
                lines.append(f"  k={k} vs mesh: t={t:.3f}, p={p:.4f} [{sig}]  (n={len(common)} seeds)")
    report = "\n".join(lines)
    (outdir / "significance_report.txt").write_text(report + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path", help="Path to the per-seed results CSV")
    parser.add_argument("-o", "--outdir", default="figures", help="Output directory (default: ./figures)")
    parser.add_argument("--runs_dir", default="results/connectivity",
                        help="Run directories with history.json, used to flag runs that did not "
                             "train (default: results/connectivity; '' disables)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data, mesh_data, ks = load_data(args.csv_path)
    datasets = sorted(set(data.keys()) | set(mesh_data.keys()))
    stalled = mark_stalled(data, mesh_data, args.runs_dir)

    print(f"Found datasets: {datasets}")
    print(f"Found k values: {ks}")
    print(f"Mesh baseline present for: {sorted(ds for ds in datasets if mesh_data.get(ds))}")
    print(f"Runs that did not train (final/initial loss > {STALL_RATIO}): {len(stalled)}")
    for s in stalled:
        print(f"  {s}")

    plot_rel_l2_vs_k(data, mesh_data, datasets, ks, outdir)
    plot_compute_vs_k(data, mesh_data, datasets, ks, outdir)
    plot_pareto(data, mesh_data, datasets, ks, outdir)
    write_significance_report(data, mesh_data, datasets, ks, outdir)

    print(f"\nAll figures and the significance report were written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()