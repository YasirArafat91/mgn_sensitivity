"""
scripts/collect_results.py
--------------------------
Reads all completed run outputs from results/connectivity/ and produces:

  results/summary_table.csv    — one row per (dataset, connectivity, k, seed)
  results/aggregated.csv       — mean ± std per (dataset, connectivity, k) across seeds
  Console LaTeX tables         — paste directly into your .tex file

Understands two run-folder naming schemes:
  knn_k{k}_{dataset}/seed{s}/        — the k-NN sweep      (connectivity="knn", k=3..16)
  mesh_baseline_{dataset}/seed{s}/   — the DeepMind mesh-edge baseline
                                        (connectivity="mesh", k=None)

Called by collect_and_report.sh, or directly:
    python scripts/collect_results.py \
        --results_dir results/connectivity \
        --output_dir  results

Re-run sweeps that supersede some v1 runs are merged with --override_dir:
a run found there replaces the run with the same (dataset, connectivity, k,
seed) from --results_dir. Each summary row records its source folder in the
`results_root` column, which the plot and ablation scripts use to find the
run's history.json. Example (Airfoil retrained with velocity-scaled noise):
    python scripts/collect_results.py \
        --results_dir results/connectivity --override_dir results/airfoil_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Collect and aggregate experiment results")
    p.add_argument("--results_dir", default="results/connectivity")
    p.add_argument("--override_dir", action="append", default=[],
                   help="Runs here replace same-(dataset, connectivity, k, seed) "
                        "runs from --results_dir; may be given more than once")
    p.add_argument("--output_dir",  default="results")
    p.add_argument("--tex_out",     default="docs/results_tables.tex",
                   help="Write complete LaTeX result tables here ('' to skip)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_run(run_dir: str) -> dict | None:
    history_path = os.path.join(run_dir, "history.json")
    stats_path   = os.path.join(run_dir, "graph_stats.json")

    if not os.path.exists(history_path):
        return None

    with open(history_path) as f:
        history = json.load(f)

    gstats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            gstats = json.load(f)

    final = history.get("final",        {})
    cost  = history.get("cost_summary", {})

    return {
        "mean_rmse":       final.get("mean_rmse"),
        "std_rmse":        final.get("std_rmse"),
        "mean_rel_l2":     final.get("mean_rel_l2"),
        "std_rel_l2":      final.get("std_rel_l2"),
        "peak_memory_mb":  cost.get("peak_memory_mb"),
        "mean_step_time_s":cost.get("mean_step_time_s"),
        "num_nodes":       gstats.get("num_nodes"),
        "num_edges":       gstats.get("num_edges"),
        "density":         gstats.get("density"),
        "avg_degree":      gstats.get("avg_degree"),
    }


def scan_results(results_dir: str) -> list:
    records = []
    if not os.path.isdir(results_dir):
        print(f"[Warning] Directory not found: {results_dir}")
        return records

    for run_name in sorted(os.listdir(results_dir)):
        run_path = os.path.join(results_dir, run_name)
        if not os.path.isdir(run_path):
            continue

        # Parse  knn_k{k}_{dataset}  or  mesh_baseline_{dataset}
        if run_name.startswith("mesh_baseline_"):
            connectivity = "mesh"
            k            = None
            dataset      = run_name[len("mesh_baseline_"):]
        elif run_name.startswith("knn_k"):
            try:
                parts        = run_name.split("_")
                k            = int(parts[1][1:])          # "k6" → 6
                dataset      = "_".join(parts[2:])        # supports "cylinder_flow"
                connectivity = "knn"
            except Exception:
                print(f"[Skip] Cannot parse run name: {run_name}")
                continue
        else:
            print(f"[Skip] Cannot parse run name: {run_name}")
            continue

        for seed_dir in sorted(os.listdir(run_path)):
            seed_path = os.path.join(run_path, seed_dir)
            if not os.path.isdir(seed_path):
                continue
            try:
                seed = int(seed_dir.replace("seed", ""))
            except ValueError:
                continue

            result = load_run(seed_path)
            if result is None:
                print(f"[Missing] {run_name}/{seed_dir} — no history.json yet")
                continue

            records.append({
                "results_root": results_dir,
                "run_name":     run_name,
                "dataset":      dataset,
                "connectivity": connectivity,
                "k":            k,
                "seed":         seed,
                **result,
            })

    return records


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(records: list) -> list:
    groups: dict = defaultdict(list)
    for r in records:
        groups[(r["dataset"], r["connectivity"], r["k"])].append(r)

    # k=None (mesh baseline) sorts before the k-NN values for a given dataset.
    def _sort_key(item):
        dataset, connectivity, k = item[0]
        return (dataset, connectivity, -1 if k is None else k)

    out = []
    for (dataset, connectivity, k), runs in sorted(groups.items(), key=_sort_key):
        def _mean(key):
            vals = [r[key] for r in runs if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        def _std(key):
            vals = [r[key] for r in runs if r.get(key) is not None]
            return float(np.std(vals)) if vals else None

        out.append({
            "dataset":        dataset,
            "connectivity":   connectivity,
            "k":              k,
            "n_seeds":        len(runs),
            "rmse_mean":      _mean("mean_rmse"),
            "rmse_std":       _std("mean_rmse"),
            "rel_l2_mean":    _mean("mean_rel_l2"),
            "rel_l2_std":     _std("mean_rel_l2"),
            "peak_memory_mb": _mean("peak_memory_mb"),
            "graph_density":  _mean("density"),
        })
    return out


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_csv(records: list, path: str, fields: list):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"[Saved] {path}  ({len(records)} rows)")


def print_latex(aggregated: list):
    knn_rows  = [r for r in aggregated if r["connectivity"] == "knn"]
    mesh_rows = [r for r in aggregated if r["connectivity"] == "mesh"]

    datasets = sorted({r["dataset"] for r in aggregated})
    k_values = sorted({r["k"] for r in knn_rows})
    idx      = {(r["dataset"], r["k"]): r for r in knn_rows}
    mesh_idx = {r["dataset"]: r for r in mesh_rows}

    sep   = "=" * 70
    hline = "\\midrule"

    # ---- Table 1: Relative L2 ----
    print(f"\n{sep}")
    print("  LaTeX Table 1 — Relative L2 error (mean ± std, 3 seeds)")
    print(f"{sep}")
    ds_header = " & ".join(
        f"\\textbf{{{d.replace('_', ' ').title()}}}" for d in datasets
    )
    print(f"\\textbf{{connectivity}} & {ds_header} \\\\")
    print(hline)
    if mesh_idx:
        cells = ["mesh (baseline)"]
        for d in datasets:
            r = mesh_idx.get(d)
            if r and r["rel_l2_mean"] is not None:
                cells.append(f"{r['rel_l2_mean']:.4f} $\\pm$ {r['rel_l2_std']:.4f}")
            else:
                cells.append("--")
        print(" & ".join(cells) + " \\\\")
        print(hline)
    for k in k_values:
        cells = [f"k={k}"]
        for d in datasets:
            r = idx.get((d, k))
            if r and r["rel_l2_mean"] is not None:
                cells.append(f"{r['rel_l2_mean']:.4f} $\\pm$ {r['rel_l2_std']:.4f}")
            else:
                cells.append("--")
        print(" & ".join(cells) + " \\\\")
    print("\\bottomrule")

    # ---- Table 2: Graph density + memory ----
    print(f"\n{sep}")
    print("  LaTeX Table 2 — Graph density and compute cost")
    print(f"{sep}")
    print("\\textbf{connectivity} & \\textbf{Edges/Node} & \\textbf{Peak Memory (MB)} \\\\")
    print(hline)
    if mesh_rows:
        dens = np.mean([r["graph_density"]  for r in mesh_rows if r["graph_density"]  is not None])
        mem  = np.mean([r["peak_memory_mb"] for r in mesh_rows if r["peak_memory_mb"] is not None])
        print(f"mesh (baseline) & {dens:.1f} & {mem:.0f} \\\\")
        print(hline)
    for k in k_values:
        recs = [r for r in knn_rows if r["k"] == k]
        dens = np.mean([r["graph_density"]  for r in recs if r["graph_density"]  is not None])
        mem  = np.mean([r["peak_memory_mb"] for r in recs if r["peak_memory_mb"] is not None])
        print(f"k={k} & {dens:.1f} & {mem:.0f} \\\\")
    print("\\bottomrule")
    print(f"{sep}\n")


DATASET_TEX_NAMES = {
    "airfoil":         "Airfoil",
    "cylinder_flow":   "CylinderFlow",
    "deforming_plate": "DeformingPlate",
    "flag_simple":     "FlagSimple",
}


def write_latex_tables(aggregated: list, path: str, n_runs: int):
    """
    Write docs-ready LaTeX tables (booktabs, same style as
    docs/experimental_setup.tex): relative L2 error per dataset × condition
    with the best mean per dataset in bold, and peak memory per dataset ×
    condition. Regenerated on every collect, so it never goes stale.
    """
    knn_rows  = [r for r in aggregated if r["connectivity"] == "knn"]
    mesh_idx  = {r["dataset"]: r for r in aggregated if r["connectivity"] == "mesh"}
    idx       = {(r["dataset"], r["k"]): r for r in knn_rows}
    datasets  = sorted({r["dataset"] for r in aggregated})
    k_values  = sorted({r["k"] for r in knn_rows})
    names     = [DATASET_TEX_NAMES.get(d, d) for d in datasets]
    conds     = ([("Mesh (baseline)", mesh_idx.get)] if mesh_idx else []) + [
        (f"$k={k}$", (lambda d, k=k: idx.get((d, k)))) for k in k_values
    ]
    seeds     = sorted({r["n_seeds"] for r in aggregated})
    n_seeds   = "/".join(str(n) for n in seeds)

    best = {}
    dec  = {}   # 4 decimals when a dataset's errors are < 0.1 (e.g. Airfoil v2)
    for d in datasets:
        vals = [g(d)["rel_l2_mean"] for _, g in conds
                if g(d) and g(d)["rel_l2_mean"] is not None]
        best[d] = min(vals) if vals else None
        dec[d]  = 4 if vals and max(vals) < 0.1 else 3

    cols = "l" + "c" * len(datasets)
    L = [
        "% " + "=" * 76,
        "% Result tables — MeshGraphNet connectivity sensitivity study",
        "% AUTO-GENERATED by scripts/collect_results.py — do not edit by hand;",
        "% re-run scripts/collect_and_report.sh after new runs complete.",
        f"% Source: {n_runs} completed runs.   Requires: \\usepackage{{booktabs}}",
        "% " + "=" * 76,
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Relative $\\ell_2$ rollout error (mean $\\pm$ std over "
        f"{n_seeds} seeds) for each connectivity condition. Bold marks the lowest "
        "mean error per dataset.}",
        "\\label{tab:results-rel-l2}",
        f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}",
        "\\toprule",
        "Condition & " + " & ".join(names) + " \\\\",
        "\\midrule",
    ]
    for i, (label, get) in enumerate(conds):
        cells = [label]
        for d in datasets:
            r = get(d)
            if not r or r["rel_l2_mean"] is None:
                cells.append("--")
                continue
            m = f"{r['rel_l2_mean']:.{dec[d]}f}"
            if best[d] is not None and r["rel_l2_mean"] == best[d]:
                m = f"\\textbf{{{m}}}"
            cells.append(f"{m} $\\pm$ {r['rel_l2_std']:.{dec[d]}f}")
        L.append(" & ".join(cells) + " \\\\")
        if i == 0 and mesh_idx:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    L += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Peak GPU memory (MB, mean over seeds) per dataset and "
        "connectivity condition. The mesh row's average degree is given in "
        "Section~\\ref{ssec:knn-graph}.}",
        "\\label{tab:results-memory}",
        f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}",
        "\\toprule",
        "Condition & " + " & ".join(names) + " \\\\",
        "\\midrule",
    ]
    for i, (label, get) in enumerate(conds):
        cells = [label]
        for d in datasets:
            r = get(d)
            mem = r["peak_memory_mb"] if r else None
            cells.append(f"{mem:,.0f}".replace(",", "{,}") if mem is not None else "--")
        L.append(" & ".join(cells) + " \\\\")
        if i == 0 and mesh_idx:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L))
    print(f"[Saved] {path}  (LaTeX result tables)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print(f"[Collect] Scanning {args.results_dir} ...")
    records = scan_results(args.results_dir)
    for odir in args.override_dir:
        print(f"[Collect] Scanning override {odir} ...")
        override = scan_results(odir)
        key = lambda r: (r["dataset"], r["connectivity"], r["k"], r["seed"])
        replaced = {key(r) for r in override}
        n_before = len(records)
        records = [r for r in records if key(r) not in replaced] + override
        print(f"[Collect]   {len(override)} runs from {odir} "
              f"({n_before + len(override) - len(records)} superseded)")
    records.sort(key=lambda r: (r["dataset"], r["connectivity"],
                                -1 if r["k"] is None else r["k"], r["seed"]))

    if not records:
        print("\n[Warning] No completed runs found.")
        print("  Run the pilot first:")
        print("    ./scripts/pilot.sh")
        return

    print(f"[Collect] {len(records)} completed runs found.\n")
    aggregated = aggregate(records)

    save_csv(
        records,
        os.path.join(args.output_dir, "summary_table.csv"),
        fields=["results_root", "run_name", "dataset", "connectivity", "k", "seed",
                "mean_rmse", "std_rmse", "mean_rel_l2", "std_rel_l2",
                "peak_memory_mb", "mean_step_time_s",
                "num_nodes", "num_edges", "density", "avg_degree"],
    )

    save_csv(
        aggregated,
        os.path.join(args.output_dir, "aggregated.csv"),
        fields=["dataset", "connectivity", "k", "n_seeds",
                "rmse_mean", "rmse_std",
                "rel_l2_mean", "rel_l2_std",
                "peak_memory_mb", "graph_density"],
    )

    print_latex(aggregated)
    if args.tex_out:
        write_latex_tables(aggregated, args.tex_out, len(records))
    print("[Done]  results/aggregated.csv is ready for figures and the paper.")


if __name__ == "__main__":
    main()
