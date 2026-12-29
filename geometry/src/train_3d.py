"""Train one coordinate-based model from one config on one split, then predict val and test rows.

Usage (from the repository root, after geometry/src/prepare_geometries.py):

    python geometry/src/train_3d.py --config geometry/configs/geo_dft_random.yaml \
        --split baseline/splits/random_seed0.json --seed 0 [--data ...] [--geometries ...] \
        [--runs-dir geometry/runs] [--run-name NAME] [--epochs N] [--torch-threads N] \
        [--device auto|cpu|cuda]

It takes the arguments of baseline/src/train.py, so baseline/src/run_batch.py can run it with
``--trainer geometry/src/train_3d.py`` (on a GPU: ``--jobs`` = runs sharing the card).

The model is described in geometry_model.py. ``geometry.reactant_product`` chooses the source of
the reactant and product coordinates (``dft`` or ``rdkit``) and ``geometry.transition_state`` adds
the DFT transition state. The three versions differ in these two keys only.

Reactions without usable geometries (geometry/results/geometry_report.json) are left out of
training, validation and test for all versions; the numbers are recorded in meta.json.

Outputs in runs/<run>/: the same files and columns as train.py and train_fp.py.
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

from paths import GEOMETRIES, REACTIONS, RUNS  # noqa: I001 (also sets the import path)

from common import (
    PREDICTION_COLUMNS,
    exit_if_run_dir_exists,
    finish_meta,
    load_reactions_with_split,
    public_meta,
    repo_rel,
    set_seed,
    sha256_file,
    start_meta,
    write_json,
    write_yaml,
)
from evaluate import evaluate_file
from train import check_regime

logger = logging.getLogger("scmr.train_3d")

KEYS = {
    "geometry": {"reactant_product", "transition_state"},
    "network": {"dim", "n_layers", "n_rbf", "cutoff", "ffn_hidden_dim", "aggregation_norm"},
    "optimisation": {"batch_reactions", "epochs", "warmup_epochs", "init_lr", "max_lr", "final_lr",
                     "grad_clip"},
}
TOP_LEVEL = {"regime", "description", "sanity", "hardware", *KEYS}


# --------------------------------------------------------------------------------------------
# Config and data
# --------------------------------------------------------------------------------------------
def load_config(path: str | Path) -> dict[str, Any]:
    """Read a config; every key of every section must be given (no silent defaults)."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    if set(cfg) - TOP_LEVEL:
        raise ValueError(f"{path}: unknown sections {sorted(set(cfg) - TOP_LEVEL)}")
    for section, keys in KEYS.items():
        given = set(cfg.get(section) or {})
        if given != keys:
            raise ValueError(f"{path}: '{section}' lacks {sorted(keys - given)}, "
                             f"unknown {sorted(given - keys)}")
    if cfg["geometry"]["reactant_product"] not in ("dft", "rdkit"):
        raise ValueError(f"{path}: geometry.reactant_product must be 'dft' or 'rdkit'")
    cfg["sanity"] = {"train_subset_n": None, "predict_train": False,
                     "val_every": 1, **(cfg.get("sanity") or {})}
    cfg["hardware"] = {"torch_threads": None, **(cfg.get("hardware") or {})}
    return cfg


def load_geometries(path: str | Path) -> dict[str, np.ndarray]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found; run geometry/src/prepare_geometries.py")
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def select_structures(geo: dict[str, np.ndarray], geometry_cfg: dict[str, Any]):
    """(coordinates, molecule index) of reactant, product and, if asked for, TS."""
    src = geometry_cfg["reactant_product"]
    out = [(geo[f"r_{src}"], geo["frag_r"]), (geo[f"p_{src}"], geo["frag_p"])]
    if geometry_cfg["transition_state"]:
        out.append((geo["ts_dft"], np.zeros_like(geo["frag_r"])))  # one structure, one frame
    return out


def barrier_table(df: pd.DataFrame, reaction_ids: np.ndarray) -> np.ndarray:
    """Barriers [reactions, 2] (forward, reverse) in the order of ``reaction_ids``."""
    wide = df.pivot(index="reaction_id", columns="direction", values="barrier")
    y = wide.loc[list(reaction_ids), ["forward", "reverse"]].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("a reaction lacks one of its two directions")
    return y


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("train_3d.py: --device cuda, but no CUDA device is available")
    return name


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def predict(net, store, idx, batch_reactions: int):
    """Scaled predictions [len(idx), 2]."""
    import torch

    net.eval()
    with torch.no_grad():
        return torch.cat([net(store.batch(part)) for part in idx.split(batch_reactions)])


def fit(net, store, y, i_train, i_val, opt_cfg: dict[str, Any], seed: int, keep: str = "best",
        val_every: int = 1):
    """Train on scaled targets; leaves the chosen weights in ``net``; returns (curve, info)."""
    import torch
    from torch import nn

    from chemprop.schedulers import build_NoamLike_LRSched

    bs, epochs, warm = (opt_cfg[k] for k in ("batch_reactions", "epochs", "warmup_epochs"))
    steps = int(np.ceil(len(i_train) / bs))
    optimiser = torch.optim.Adam(net.parameters(), opt_cfg["init_lr"])
    schedule = build_NoamLike_LRSched(optimiser, warm * steps, max(epochs - warm, 1) * steps,
                                      opt_cfg["init_lr"], opt_cfg["max_lr"], opt_cfg["final_lr"])
    loss_fn = nn.MSELoss()
    rng = torch.Generator().manual_seed(seed)  # batch order, the same on every device
    best = {"val_loss": float("inf"), "epoch": None, "state": None}
    curve = []
    for epoch in range(epochs):
        t0 = time.perf_counter()
        net.train()
        total = torch.zeros((), device=y.device)
        order = torch.randperm(len(i_train), generator=rng).to(y.device)
        for part in i_train[order].split(bs):
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(net(store.batch(part)), y[part])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), opt_cfg["grad_clip"])
            optimiser.step()
            schedule.step()
            total += loss.detach() * len(part)
        if (epoch + 1) % val_every == 0 or epoch == epochs - 1:
            val_loss = float(loss_fn(predict(net, store, i_val, 4 * bs), y[i_val]))
        else:
            val_loss = None
        train_loss = float(total) / len(i_train)
        if not np.isfinite(train_loss) or (val_loss is not None and not np.isfinite(val_loss)):
            raise FloatingPointError(f"loss is not finite in epoch {epoch}")
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                      "epoch_time_s": time.perf_counter() - t0})
        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info("epoch %d: train %.4f val %s (%.1f s)", epoch, train_loss, val_loss,
                        curve[-1]["epoch_time_s"])
        if val_loss is not None and val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(net.state_dict())}
    if keep == "best":
        net.load_state_dict(best["state"])
    return curve, {"best_epoch": best["epoch"], "best_val_loss_scaled_mse": best["val_loss"]}


# --------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------
def run(config_path: Path, split_path: Path, seed: int, data_path: Path, runs_dir: Path,
        run_name: str | None = None, geometries_path: Path = GEOMETRIES,
        device: str = "auto", overrides: dict[str, Any] | None = None) -> Path:
    import torch

    cfg = load_config(config_path)
    overrides = overrides or {}
    if overrides.get("epochs") is not None:
        cfg["optimisation"]["epochs"] = int(overrides["epochs"])
    if overrides.get("torch_threads") is not None:
        cfg["hardware"]["torch_threads"] = int(overrides["torch_threads"])
    device = resolve_device(device)

    df, split, split_summary = load_reactions_with_split(data_path, split_path)
    check_regime(cfg, split)
    geo = load_geometries(geometries_path)
    name = run_name or f"{config_path.stem}__{split['name']}__seed{seed}"
    run_dir = exit_if_run_dir_exists(runs_dir, name)

    log_fh = logging.FileHandler(run_dir / "train.log")
    log_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(log_fh)
    root.setLevel(logging.INFO)

    torch.set_num_threads(cfg["hardware"]["torch_threads"] or os.cpu_count())
    meta = start_meta(seed=seed, split_path=split_path, split=split, data_path=data_path,
                      device=device)
    meta["run_name"] = name
    meta["config_file"] = repo_rel(config_path)
    meta["split_check"] = split_summary
    meta["geometries_file"] = repo_rel(geometries_path)
    meta["geometries_sha256"] = sha256_file(geometries_path)
    meta["hardware"] = {"torch_threads": torch.get_num_threads(), "device": device,
                        "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    write_json(run_dir / "meta.json", public_meta(meta))
    try:
        resolved = copy.deepcopy(cfg)
        resolved["run"] = {
            "config_file": repo_rel(config_path), "split_file": repo_rel(split_path),
            "data_file": repo_rel(data_path), "geometries_file": repo_rel(geometries_path),
            "runs_dir": repo_rel(runs_dir), "run_dir": repo_rel(run_dir), "seed": seed}
        write_yaml(run_dir / "config.yaml", resolved)
        _run(cfg, df, geo, seed, run_dir, meta, device)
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


def _run(cfg, df, geo, seed, run_dir, meta, device) -> None:
    import torch

    from geometry_model import GeometryReactionModel, GeometryStore

    set_seed(seed)
    part_of = df.drop_duplicates("reaction_id").set_index("reaction_id")["split"]
    known = np.isin(geo["reaction_id"], part_of.index.to_numpy(dtype=str))
    ids = geo["reaction_id"][known]
    part = part_of.loc[list(ids)].to_numpy()
    if cfg["sanity"]["train_subset_n"] is not None:
        pool = np.flatnonzero(part == "train")
        chosen = np.random.default_rng(seed).choice(pool, cfg["sanity"]["train_subset_n"],
                                                    replace=False)
        drop = np.setdiff1d(pool, chosen)
        part[drop] = "unused"
    n_all = part_of.value_counts()
    meta["n_reactions_without_geometry"] = {
        p: int(n_all.get(p, 0)) - int((part_of.loc[list(ids)] == p).sum())
        for p in ("train", "val", "test")}

    t0 = time.perf_counter()
    count = np.diff(geo["start"])
    atom_ok = np.repeat(known, count)
    start = np.concatenate([[0], np.cumsum(count[known])])
    structures = [(x[atom_ok], f[atom_ok]) for x, f in select_structures(geo, cfg["geometry"])]
    store = GeometryStore(geo["z"][atom_ok], start, structures, cfg["network"]["cutoff"], device)
    t_feat = time.perf_counter() - t0

    idx = {p: torch.as_tensor(np.flatnonzero(part == p), device=device)
           for p in ("train", "val", "test")}
    logger.info("reactions: %s", {p: len(v) for p, v in idx.items()})
    for p in ("train", "val"):
        if len(idx[p]) == 0:
            raise ValueError(f"split part '{p}' is empty")
    y = barrier_table(df, ids)
    # Target scaling fitted on training rows only (mean and population s.d., as Chemprop does).
    y_train = y[part == "train"]
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    y_scaled = torch.as_tensor((y - y_mean) / y_std, dtype=torch.float32, device=device)

    torch.manual_seed(seed)  # weight initialisation (on the CPU, the same for every device)
    net = GeometryReactionModel(use_ts=cfg["geometry"]["transition_state"],
                                **cfg["network"]).to(device)
    meta["n_parameters"] = int(sum(p.numel() for p in net.parameters()))
    keep = "last" if cfg["sanity"]["predict_train"] else "best"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    curve, info = fit(net, store, y_scaled, idx["train"], idx["val"], cfg["optimisation"], seed, keep,
                      cfg["sanity"]["val_every"])
    t_fit = time.perf_counter() - t1

    (run_dir / "checkpoints").mkdir()
    torch.save(net.state_dict(), run_dir / "checkpoints" / f"{keep}.pt")

    rows = df.set_index(["reaction_id", "direction"])
    frames = []
    for label in (("train",) if cfg["sanity"]["predict_train"] else ()) + ("val", "test"):
        if len(idx[label]) == 0:
            continue
        pred = predict(net, store, idx[label], 128).double().cpu().numpy() * y_std + y_mean
        rid = ids[idx[label].cpu().numpy()]
        for k, direction in enumerate(("forward", "reverse")):
            f = rows.loc[[(r, direction) for r in rid]].reset_index()
            f = f[["row_id", "reaction_id", "family", "rxn_type", "direction", "barrier"]]
            f = f.rename(columns={"barrier": "true"})
            frames.append(f.assign(predicted=pred[:, k], split=label, seed=seed))
    pred = pd.concat(frames, ignore_index=True)
    pred = pred.sort_values(["split", "row_id"], kind="stable")
    pred[PREDICTION_COLUMNS].to_csv(run_dir / "predictions.csv", index=False, float_format="%.6f")
    evaluate_file(run_dir)

    lc = pd.DataFrame(curve)
    lc["val_rmse_kcal_mol"] = np.sqrt(lc["val_loss"].astype(float)) * y_std
    lc[["epoch", "train_loss", "val_loss", "val_rmse_kcal_mol", "epoch_time_s"]].to_csv(
        run_dir / "learning_curve.csv", index=False, float_format="%.6g")
    meta["timing"] = {"featurisation_s": round(t_feat, 3), "fit_s": round(t_fit, 3),
                      "epochs_run": len(curve),
                      "mean_epoch_time_s": round(float(lc["epoch_time_s"].mean()), 3)}
    if device == "cuda":
        meta["hardware"]["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    meta["checkpoint"] = {"selection": "best_val_loss" if keep == "best" else "last",
                          "path": f"checkpoints/{keep}.pt", **info}
    meta["target_scaler"] = {"mean_kcal_mol": y_mean, "std_kcal_mol": y_std}
    meta["n_rows"] = {p: 2 * len(v) for p, v in idx.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train one coordinate-based reaction model")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data", type=Path, default=REACTIONS)
    ap.add_argument("--geometries", type=Path, default=GEOMETRIES)
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override optimisation.epochs")
    ap.add_argument("--torch-threads", type=int, default=None, help="override hardware.torch_threads")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_dir = run(a.config, a.split, a.seed, a.data, a.runs_dir, a.run_name, a.geometries, a.device,
                  overrides={"epochs": a.epochs, "torch_threads": a.torch_threads})
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
