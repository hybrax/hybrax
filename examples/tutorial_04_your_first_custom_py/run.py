"""Tutorial 4: replace the reaction module and scale estimation, and measure
what scaling buys.

Trains custom.py's MLP on demo_batch with unit scales and with estimated
scales, 10 seeds each, then compares them by R^2 in physical space (the fair
comparison: their losses live in different units).

See docs/source/tutorials/04_your_first_custom_py.md for the narrated version.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hybrax.format as hxf

HERE = Path(__file__).parent
SEEDS = range(10)
ENV = {
    **os.environ,
    "JAX_PLATFORMS": "cpu",
    "MPLBACKEND": "Agg",
}


def hxt_cli(*args):
    proc = subprocess.run(
        [sys.executable, "-m", "hybrax.train.cli", *args],
        cwd=HERE,
        env=ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout + proc.stderr)
    return proc.stdout + proc.stderr


_collection = hxf.serialization.load_process_collection(HERE / "data.json")


def r2_by_target(run_dir):
    """Physical-space R^2 per target, averaged over processes."""
    df = pd.read_csv(HERE / run_dir / "predictions.csv")
    per_target = {}
    for name, process in _collection.processes.items():
        proc_df = df[df["process"] == name]
        t_pred = proc_df["t"].to_numpy()
        for species in ("biomass", "glucose", "product"):
            comp = process.reactor_medium.components[species].concentration
            t_meas = np.asarray(comp.times)
            y_meas = np.asarray(comp.values)
            y_pred = np.interp(t_meas, t_pred, proc_df[f"c_{species}"].to_numpy())
            ss_res = np.sum((y_meas - y_pred) ** 2)
            ss_tot = np.sum((y_meas - y_meas.mean()) ** 2)
            per_target.setdefault(species, []).append(1 - ss_res / ss_tot)
    return {k: float(np.mean(v)) for k, v in per_target.items()}


hxt_cli(
    "prepare",
    "--config",
    "prepare-config.json",
    "--output-dir",
    "prepared",
    "--overwrite",
)


# Check what training would build (hooks, trainable fields, layout, scales).
print(hxt_cli("train", "--config", "train-scaled.json", "--dry-run"))


def train_seed(scales, seed):
    """Train one seed from train-<scales>.json into run_<scales>_s<seed>."""
    config = json.loads((HERE / f"train-{scales}.json").read_text())
    config["train"]["seed"] = seed
    config["output"]["dir"] = f"run_{scales}_s{seed}"
    path = HERE / f"train-{scales}-s{seed}.json"
    path.write_text(json.dumps(config, indent=2))
    hxt_cli("train", "--config", path.name, "--overwrite")
    path.unlink()  # the run directory keeps its own copy as config.json
    return {"scales": scales, "seed": seed, **r2_by_target(f"run_{scales}_s{seed}")}


jobs = [(scales, seed) for scales in ("unit", "scaled") for seed in SEEDS]
with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
    r2 = pd.DataFrame(pool.map(lambda job: train_seed(*job), jobs))

print(r2.groupby("scales")[["biomass", "glucose", "product"]].agg(["mean", "min"]))

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
for ax, species in zip(axes, ("biomass", "glucose", "product")):
    for pos, scales in enumerate(("unit", "scaled")):
        y = r2[r2["scales"] == scales][species].to_numpy()
        ax.plot(np.full_like(y, pos), y, "o", alpha=0.6)
        ax.plot([pos - 0.2, pos + 0.2], [y.mean()] * 2, color="black")
    ax.set_xticks([0, 1], ["unit scales", "estimated scales"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_title(species)
axes[0].set_ylabel("R² (physical space)")
fig.tight_layout()
fig.savefig(HERE / "r2_seeds.png")
print(f"R^2 plot: {HERE / 'r2_seeds.png'}")

hxt_cli(
    "forward",
    "--config",
    "forward-config.json",
    "--output-dir",
    "run_scaled_s0/forward",
    "--overwrite",
)
print(f"forward plot: {HERE / 'run_scaled_s0/forward/plots/run_1.png'}")
