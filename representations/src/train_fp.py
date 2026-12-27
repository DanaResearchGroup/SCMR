"""Train one reaction-fingerprint model from one config on one split, then predict val and test rows.

Usage (from the repository root):

    python representations/src/train_fp.py --config representations/configs/fp_random.yaml \
        --split baseline/splits/random_seed0.json --seed 0 \
        [--data baseline/data/processed/reactions.csv] [--runs-dir representations/runs] \
        [--run-name NAME] [--epochs N] [--torch-threads N]

Default run name: <config stem>__<split name>__seed<k>.

Model: a fixed (not learned) difference fingerprint of the reaction, followed by a feed-forward
network. For each side of the reaction (all molecules of the side together, explicit hydrogens
kept, atom-map numbers removed) the Morgan count fingerprint is computed with RDKit; the input
vector is fingerprint(products) - fingerprint(reactants). The network, the loss, the optimiser,
the learning-rate schedule, the number of epochs, the batch size and the choice of the final
weights (epoch of lowest validation loss) are those of the Chemprop models in
baseline/src/train.py: the fingerprint replaces the learned graph encoder and nothing else.

Outputs in runs/<run>/ (same files and columns as train.py): config.yaml, meta.json,
predictions.csv, metrics.json, learning_curve.csv, train.log, checkpoints/best.pt (git-ignored).
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_BASELINE_SRC = Path(__file__).resolve().parents[2] / "baseline" / "src"
sys.path.insert(0, str(_BASELINE_SRC))
from common import (  # noqa: E402
    DEFAULT_DATA,
    PREDICTION_COLUMNS,
    REPO_ROOT,
    exit_if_run_dir_exists,
    finish_meta,
    load_reactions_with_split,
    public_meta,
    repo_rel,
    set_seed,
    start_meta,
    write_json,
    write_yaml,
)
from evaluate import evaluate_file  # noqa: E402
from train import check_regime, split_reaction_smiles  # noqa: E402

logger = logging.getLogger("scmr.train_fp")

DEFAULT_RUNS_DIR = REPO_ROOT / "representations" / "runs"

SECTIONS = {
    "fingerprint": {"kind": "morgan_count_difference", "radius": 3, "n_bits": 2048,
                    "use_chirality": False},
    "network": {"hidden_dim": 300, "n_hidden_layers": 1, "dropout": 0.0},
    "optimisation": {"batch_size": 64, "epochs": 50, "warmup_epochs": 2, "init_lr": 1.0e-4,
                     "max_lr": 1.0e-3, "final_lr": 1.0e-4},
    "hardware": {"torch_threads": None},
}


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------
def load_config(path: str | Path) -> dict[str, Any]:
    """Read a config; every key of every section must be given (no silent defaults)."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    for section, keys in SECTIONS.items():
        given = cfg.get(section) or {}
        unknown = set(given) - set(keys)
        if unknown:
            raise ValueError(f"{path}: unknown keys in '{section}': {sorted(unknown)}")
        if section == "hardware":
            cfg[section] = {**keys, **given}
            continue
        missing = set(keys) - set(given)
        if missing:
            raise ValueError(f"{path}: '{section}' lacks {sorted(missing)}")
        cfg[section] = dict(given)
    if cfg["fingerprint"]["kind"] != "morgan_count_difference":
        raise ValueError("fingerprint.kind must be 'morgan_count_difference'")
    return cfg


# --------------------------------------------------------------------------------------------
# Fingerprints
# --------------------------------------------------------------------------------------------
def side_fingerprint(smiles: str, generator) -> np.ndarray:
    """Morgan count fingerprint of one side of a reaction (explicit hydrogens kept)."""
    from rdkit import Chem

    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles!r}")
    return generator.GetCountFingerprintAsNumPy(mol).astype(np.float32)


def difference_fingerprints(rxn_smiles: list[str], radius: int, n_bits: int,
                            use_chirality: bool = False) -> np.ndarray:
    """fingerprint(products) - fingerprint(reactants) for every reaction SMILES, shape (n, n_bits).

    Atom-map numbers are removed first, so the vector does not depend on the atom mapping.
    """
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality)
    cache: dict[str, np.ndarray] = {}

    def fp(smiles: str) -> np.ndarray:
        if smiles not in cache:
            cache[smiles] = side_fingerprint(smiles, generator)
        return cache[smiles]

    out = np.zeros((len(rxn_smiles), n_bits), dtype=np.float32)
    for i, rxn in enumerate(rxn_smiles):
        reactants, products = split_reaction_smiles(rxn)
        out[i] = fp(products) - fp(reactants)
    return out


# --------------------------------------------------------------------------------------------
# Model and training
# --------------------------------------------------------------------------------------------
def build_network(n_in: int, hidden_dim: int, n_hidden_layers: int, dropout: float):
    """Feed-forward network with the layout of Chemprop's RegressionFFN (ReLU, one output)."""
    from torch import nn

    layers: list[nn.Module] = [nn.Linear(n_in, hidden_dim)]
    for _ in range(n_hidden_layers - 1):
        layers += [nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim)]
    layers += [nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)]
    return nn.Sequential(*layers)


def fit(x_train, y_train, x_val, y_val, cfg: dict[str, Any], seed: int):
    """Train on standard-scaled targets; return (network with best weights, curve rows, info)."""
    import torch
    from torch import nn

    from chemprop.schedulers import build_NoamLike_LRSched

    opt_cfg, net_cfg = cfg["optimisation"], cfg["network"]
    torch.manual_seed(seed)  # weight initialisation
    net = build_network(x_train.shape[1], net_cfg["hidden_dim"], net_cfg["n_hidden_layers"],
                        net_cfg["dropout"])
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32)).reshape(-1, 1)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32)).reshape(-1, 1)

    n, bs, epochs = len(xt), opt_cfg["batch_size"], opt_cfg["epochs"]
    steps_per_epoch = int(np.ceil(n / bs))
    optimiser = torch.optim.Adam(net.parameters(), opt_cfg["init_lr"])
    warmup_steps = opt_cfg["warmup_epochs"] * steps_per_epoch
    cooldown_steps = (epochs - opt_cfg["warmup_epochs"]) * steps_per_epoch
    schedule = build_NoamLike_LRSched(optimiser, warmup_steps, cooldown_steps, opt_cfg["init_lr"],
                                      opt_cfg["max_lr"], opt_cfg["final_lr"])
    loss_fn = nn.MSELoss()
    shuffle_rng = torch.Generator().manual_seed(seed)  # batch order

    best = {"val_loss": float("inf"), "epoch": None, "state": None}
    curve = []
    for epoch in range(epochs):
        t0 = time.perf_counter()
        net.train()
        order = torch.randperm(n, generator=shuffle_rng)
        total = 0.0
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            optimiser.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx])
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(xv), yv))
        curve.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss,
                      "epoch_time_s": time.perf_counter() - t0})
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(net.state_dict())}
    net.load_state_dict(best["state"])
    net.eval()
    return net, curve, {"best_epoch": best["epoch"], "best_val_loss_scaled_mse": best["val_loss"]}


def predict(net, x: np.ndarray, y_mean: float, y_std: float) -> np.ndarray:
    import torch

    with torch.no_grad():
        scaled = net(torch.from_numpy(x)).numpy().reshape(-1)
    return scaled * y_std + y_mean


# --------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------
def run(config_path: Path, split_path: Path, seed: int, data_path: Path, runs_dir: Path,
        run_name: str | None = None, overrides: dict[str, Any] | None = None) -> Path:
    import torch

    cfg = load_config(config_path)
    overrides = overrides or {}
    if overrides.get("epochs") is not None:
        cfg["optimisation"]["epochs"] = int(overrides["epochs"])
    if overrides.get("torch_threads") is not None:
        cfg["hardware"]["torch_threads"] = int(overrides["torch_threads"])

    df, split, split_summary = load_reactions_with_split(data_path, split_path)
    check_regime(cfg, split)
    name = run_name or f"{config_path.stem}__{split['name']}__seed{seed}"
    run_dir = exit_if_run_dir_exists(runs_dir, name)

    log_fh = logging.FileHandler(run_dir / "train.log")
    log_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(log_fh)
    root.setLevel(logging.INFO)

    threads = cfg["hardware"]["torch_threads"] or os.cpu_count()
    torch.set_num_threads(threads)
    meta = start_meta(seed=seed, split_path=split_path, split=split, data_path=data_path)
    meta["run_name"] = name
    meta["config_file"] = repo_rel(config_path)
    meta["split_check"] = split_summary
    meta["hardware"] = {"torch_threads": threads}
    write_json(run_dir / "meta.json", public_meta(meta))
    try:
        _run(cfg, config_path, split_path, df, seed, data_path, runs_dir, run_dir, meta)
        write_json(run_dir / "meta.json", finish_meta(meta, status="completed"))
        logger.info("done: %s", run_dir)
    except BaseException as exc:
        logger.exception("run failed: %s", run_dir)
        write_json(run_dir / "meta.json", finish_meta(meta, status="failed", error=exc))
        raise
    finally:
        root.removeHandler(log_fh)
        log_fh.close()
    return run_dir


def _run(cfg, config_path, split_path, df, seed, data_path, runs_dir, run_dir, meta) -> None:
    import torch

    set_seed(seed)
    parts = {p: df[df["split"] == p].reset_index(drop=True) for p in ("train", "val", "test")}
    for p in ("train", "val"):
        if parts[p].empty:
            raise ValueError(f"split part '{p}' is empty")
    logger.info("rows: %s", {p: len(v) for p, v in parts.items()})

    resolved = copy.deepcopy(cfg)
    resolved["run"] = {
        "config_file": repo_rel(config_path), "split_file": repo_rel(split_path),
        "data_file": repo_rel(data_path), "runs_dir": repo_rel(runs_dir),
        "run_dir": repo_rel(run_dir), "seed": seed,
    }
    resolved["hardware"]["torch_threads"] = meta["hardware"]["torch_threads"]
    write_yaml(run_dir / "config.yaml", resolved)

    fp_cfg = cfg["fingerprint"]
    t0 = time.perf_counter()
    x = {p: difference_fingerprints(v["rxn_smiles"].tolist(), fp_cfg["radius"], fp_cfg["n_bits"],
                                    fp_cfg["use_chirality"])
         for p, v in parts.items() if not v.empty}
    t_feat = time.perf_counter() - t0
    logger.info("featurisation time: %.2f s", t_feat)

    # Target scaling fitted on training rows only (mean and population s.d., as Chemprop does).
    y_train = parts["train"]["barrier"].to_numpy(dtype=float)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    logger.info("train target scaler: mean=%.4f std=%.4f kcal/mol", y_mean, y_std)

    t_fit0 = time.perf_counter()
    net, curve, info = fit(
        x["train"], (y_train - y_mean) / y_std,
        x["val"], (parts["val"]["barrier"].to_numpy(dtype=float) - y_mean) / y_std, cfg, seed)
    t_fit = time.perf_counter() - t_fit0
    meta["n_parameters"] = int(sum(p.numel() for p in net.parameters()))
    logger.info("best epoch %s, val loss %.4f", info["best_epoch"], info["best_val_loss_scaled_mse"])

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    torch.save(net.state_dict(), ckpt_dir / "best.pt")

    frames = []
    for label in ("val", "test"):
        if label not in x:
            continue
        part = parts[label]
        frame = part[["row_id", "reaction_id", "family", "rxn_type", "direction"]].copy()
        frame["true"] = part["barrier"].to_numpy()
        frame["predicted"] = predict(net, x[label], y_mean, y_std)
        frame["split"] = label
        frame["seed"] = seed
        frames.append(frame)
    pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS].to_csv(
        run_dir / "predictions.csv", index=False, float_format="%.6f")
    evaluate_file(run_dir)

    lc = pd.DataFrame(curve)
    lc["val_rmse_kcal_mol"] = np.sqrt(lc["val_loss"]) * y_std
    lc[["epoch", "train_loss", "val_loss", "val_rmse_kcal_mol", "epoch_time_s"]].to_csv(
        run_dir / "learning_curve.csv", index=False, float_format="%.6g")

    epoch_times = [c["epoch_time_s"] for c in curve]
    meta["timing"] = {
        "featurisation_s": round(t_feat, 3), "fit_s": round(t_fit, 3),
        "epochs_run": len(epoch_times),
        "mean_epoch_time_s": round(float(np.mean(epoch_times)), 3),
    }
    meta["checkpoint"] = {"selection": "best_val_loss", "path": "checkpoints/best.pt",
                          "best_epoch": info["best_epoch"],
                          "best_val_loss_scaled_mse": info["best_val_loss_scaled_mse"]}
    meta["target_scaler"] = {"mean_kcal_mol": y_mean, "std_kcal_mol": y_std}
    meta["n_rows"] = {p: int(len(v)) for p, v in parts.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train one reaction-fingerprint model")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override optimisation.epochs")
    ap.add_argument("--torch-threads", type=int, default=None, help="override hardware.torch_threads")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_dir = run(a.config, a.split, a.seed, a.data, a.runs_dir, a.run_name,
                  overrides={"epochs": a.epochs, "torch_threads": a.torch_threads})
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
