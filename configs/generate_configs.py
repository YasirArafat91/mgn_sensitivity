"""
generate_configs.py
-------------------
Generates one YAML config file per (k, dataset) combination
into configs/connectivity/.

Run from the project root:
    python configs/generate_configs.py
"""

import os
import yaml

DATASETS = ["airfoil", "cylinder_flow", "flag_simple", "deforming_plate"]
K_VALUES = [3, 6, 9, 12, 16]
SEEDS    = [0, 1, 2]

DATASET_OUTPUT_SIZES = {
    "airfoil":         2,   # velocity_x, velocity_y
    "cylinder_flow":   2,   # velocity_x, velocity_y
    "flag_simple":     3,   # displacement x, y, z
    "deforming_plate": 3,   # displacement x, y, z
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "connectivity")
os.makedirs(OUT_DIR, exist_ok=True)

generated = []
for dataset in DATASETS:
    for k in K_VALUES:
        cfg = {
            "experiment": {
                "name":    f"knn_k{k}_{dataset}",
                "type":    "connectivity",
                "variant": "knn",
            },
            "connectivity": {
                "type": "knn",
                "k":    k,
            },
            "dataset": {
                "name":          dataset,
                "data_fraction": 1.0,
            },
            "model": {
                "output_size": DATASET_OUTPUT_SIZES[dataset],
            },
        }
        fname = os.path.join(OUT_DIR, f"knn_k{k}_{dataset}.yaml")
        with open(fname, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        generated.append(fname)

print(f"Generated {len(generated)} config files in {OUT_DIR}/")
for f in generated:
    print(f"  {os.path.basename(f)}")
