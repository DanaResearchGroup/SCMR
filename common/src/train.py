"""Train one Chemprop model from one config on one split, then predict val and test rows.

Usage (from the repository root):

    python common/src/train.py --config baseline/configs/cgr_random.yaml \
        --split common/splits/random_seed0.json --seed 0 \
        [--data common/data/processed/reactions.csv] [--runs-dir baseline/runs] \
        [--run-name NAME] [--epochs N] [--num-workers N] [--torch-threads N] \
        [--init-from RUN_DIR_OR_CKPT]

Default run name: <config stem>__<split name>__seed<k>.

The reaction representation is set by ``model.representation`` in the config:

* ``cgr`` (default): the condensed graph of reaction, built from the atom-mapped reaction SMILES.
* ``two_graph``: the reactant side and the product side as two separate molecular graphs
  (Chemprop's multicomponent model). The atom-map numbers are removed before featurisation, so
  the model receives no information on which atom of the reactant is which atom of the product.
* ``mapped_difference``: the same two graphs and shared encoder, but with the atom mapping:
  the atom embeddings of the two sides are subtracted atom by atom before aggregation
  (``mapped_difference.py``). Needs ``reorder_atoms: true``.

How Chemprop is used: the run builds the `chemprop train` CLI argument namespace from the
installed v2.3.1 CLI parser (so every value we do not set is the CLI default), overrides it with
the `chemprop:` section of the config, and then calls the CLI's own helpers
(`make_datapoints`, `make_dataset`, `normalize_inputs`, `build_model`, `build_dataloader`). The
Lightning trainer is set up the way `chemprop.cli.train.train_model` sets it up (checkpoint on the
tracking metric, early stopping with patience = epochs, deterministic when a seed is given). Our
own code handles the data (rows, split, sanity options) and the outputs.

With --init-from the weights start from the best checkpoint of another run instead of from a random
initialisation (see init_model_from_checkpoint); everything else is unchanged.

Outputs in runs/<run>/: config.yaml (resolved), meta.json, predictions.csv, metrics.json,
learning_curve.csv, train.log, checkpoints/ (best checkpoint only; git-ignored).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_RUNS_DIR,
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

logger = logging.getLogger("scmr.train")

# Chemprop CLI arguments declared with nargs="+" (lists); configs give a scalar.
_LIST_ARGS = {"message_hidden_dim", "depth", "ffn_hidden_dim"}

REPRESENTATIONS = ("cgr", "two_graph", "mapped_difference")
TWO_INPUT_REPRESENTATIONS = ("two_graph", "mapped_difference")
# Column names given to Chemprop for the two molecule inputs of these representations.
TWO_GRAPH_COLUMNS = ["reactant_smiles", "product_smiles"]

DEFAULT_SECTIONS = {
    "model": {"representation": "cgr"},
    "training": {"checkpoint_selection": "best_val_loss", "val_check_every_n_epochs": 1},
    "sanity": {"train_subset_n": None, "shuffle_labels": False, "predict_train": False},
    "hardware": {"accelerator": "cpu", "num_workers": 0, "torch_threads": None},
}


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------
def build_cli_parser():
    """The `chemprop train` argument parser of the installed Chemprop version."""
    from configargparse import ArgumentParser

    from chemprop.cli.common import add_common_args
    from chemprop.cli.train import add_train_args

    return add_train_args(add_common_args(ArgumentParser()))


def cli_defaults() -> dict[str, Any]:
    return vars(build_cli_parser().parse_args([]))


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    if "chemprop" not in cfg:
        raise ValueError(f"{path}: config lacks a 'chemprop' section")
    for section, defaults in DEFAULT_SECTIONS.items():
        merged = dict(defaults)
        merged.update(cfg.get(section) or {})
        unknown = set(merged) - set(defaults)
        if unknown:
            raise ValueError(f"{path}: unknown keys in '{section}': {sorted(unknown)}")
        cfg[section] = merged
    if cfg["model"]["representation"] not in REPRESENTATIONS:
        raise ValueError(f"model.representation must be one of {REPRESENTATIONS}")
    if (cfg["model"]["representation"] == "mapped_difference"
            and not cfg["chemprop"].get("reorder_atoms")):
        raise ValueError("model.representation 'mapped_difference' needs chemprop.reorder_atoms: true")
    if cfg["training"]["checkpoint_selection"] not in ("best_val_loss", "last"):
        raise ValueError("training.checkpoint_selection must be 'best_val_loss' or 'last'")
    return cfg


def build_chemprop_args(cfg: dict[str, Any], seed: int):
    """CLI namespace: v2.3.1 defaults, overridden by the config's chemprop section."""
    from chemprop.cli.train import process_train_args

    args = build_cli_parser().parse_args([])
    for key, value in cfg["chemprop"].items():
        if not hasattr(args, key):
            raise ValueError(f"'{key}' is not a chemprop train CLI argument")
        if key in _LIST_ARGS and not isinstance(value, list):
            value = [value]
        setattr(args, key, value)
    args.num_workers = cfg["hardware"]["num_workers"]
    args.accelerator = cfg["hardware"]["accelerator"]
    args.devices = 1
    args.data_seed = seed  # shuffling of training batches (SeededSampler)
    args.pytorch_seed = seed  # weight initialisation; also makes the trainer deterministic
    if cfg["model"]["representation"] in TWO_INPUT_REPRESENTATIONS:
        args.smiles_columns = list(TWO_GRAPH_COLUMNS)
    else:
        args.reaction_columns = ["rxn_smiles"]
    args.target_columns = ["barrier"]
    return process_train_args(args)


def check_regime(cfg: dict[str, Any], split: dict[str, Any]) -> None:
    """A config with a regime may only be used with splits of that regime (null = any)."""
    want = cfg.get("regime")
    if want is None:
        return
    allowed = {want, "random_ungrouped"} if want == "random" else {want}
    if split["regime"] not in allowed:
        raise ValueError(
            f"config regime '{want}' does not match split '{split['name']}' regime '{split['regime']}'"
        )


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def apply_sanity_options(df: pd.DataFrame, cfg: dict[str, Any], seed: int) -> tuple[pd.DataFrame, dict]:
    """Subset training reactions and/or shuffle training targets, as set in cfg['sanity']."""
    info: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    n_sub = cfg["sanity"]["train_subset_n"]
    if n_sub is not None:
        train_ids = np.array(sorted(df.loc[df["split"] == "train", "reaction_id"].unique()))
        if n_sub > len(train_ids):
            raise ValueError(f"train_subset_n={n_sub} exceeds {len(train_ids)} training reactions")
        keep = set(rng.choice(train_ids, size=n_sub, replace=False))
        df = df[(df["split"] != "train") | df["reaction_id"].isin(keep)].reset_index(drop=True)
        info["train_subset_reaction_ids"] = sorted(keep)
    df = df.copy()
    df["target"] = df["barrier"]
    if cfg["sanity"]["shuffle_labels"]:
        idx = np.flatnonzero(df["split"].to_numpy() == "train")
        df.loc[idx, "target"] = df["barrier"].to_numpy()[rng.permutation(idx)]
        info["shuffle_labels"] = True
    return df, info


_ATOM_MAP = re.compile(r":\d+(?=\])")


def strip_atom_maps(smiles: str) -> str:
    """Remove the atom-map numbers from a SMILES string (``[C:1]`` becomes ``[C]``)."""
    return _ATOM_MAP.sub("", smiles)


def split_reaction_smiles(rxn_smiles: str, strip_maps: bool = True) -> tuple[str, str]:
    """Reactant side and product side of ``reactants>>products``, by default without atom-map
    numbers.

    Several molecules on one side stay in one dot-separated SMILES, i.e. one disconnected graph.
    """
    sides = rxn_smiles.split(">>")
    if len(sides) != 2 or not sides[0] or not sides[1]:
        raise ValueError(f"not a 'reactants>>products' reaction SMILES: {rxn_smiles!r}")
    if not strip_maps:
        return sides[0], sides[1]
    return strip_atom_maps(sides[0]), strip_atom_maps(sides[1])


def check_atom_alignment(reactant_points, product_points) -> None:
    """Atom i of the reactant graph must be atom i of the product graph (same map number and
    element) in every reaction; raises ValueError otherwise."""
    for k, (r, p) in enumerate(zip(reactant_points, product_points)):
        a = [(x.GetAtomMapNum(), x.GetAtomicNum()) for x in r.mol.GetAtoms()]
        b = [(x.GetAtomMapNum(), x.GetAtomicNum()) for x in p.mol.GetAtoms()]
        if a != b or any(m == 0 for m, _ in a) or len({m for m, _ in a}) != len(a):
            raise ValueError(f"row {k}: reactant and product atoms are not aligned by atom map")


def make_reaction_dataset(part: pd.DataFrame, targets: np.ndarray, args, representation: str = "cgr"):
    from chemprop.cli.utils.parsing import make_dataset, make_datapoints

    if representation in TWO_INPUT_REPRESENTATIONS:
        from chemprop.data import MulticomponentDataset

        # two_graph: no atom-map numbers. mapped_difference: map numbers kept and the atoms of
        # both sides put in map-number order (args.reorder_atoms), so that atom i of the reactant
        # graph and atom i of the product graph are the same atom.
        keep_maps = representation == "mapped_difference"
        sides = [split_reaction_smiles(s, strip_maps=not keep_maps) for s in part["rxn_smiles"]]
        mol_data, _ = make_datapoints(
            smiss=[[r for r, _ in sides], [p for _, p in sides]],
            rxnss=None,
            Y=targets.reshape(-1, 1).astype(float),
            weights=None,
            lt_mask=None,
            gt_mask=None,
            X_d=None,
            V_fss=None,
            E_fss=None,
            V_dss=None,
            molecule_featurizers=None,
            keep_h=args.keep_h,
            add_h=args.add_h,
            ignore_stereo=args.ignore_stereo,
            reorder_atoms=args.reorder_atoms,
            use_cuikmolmaker_featurization=False,
            n_workers=args.num_workers,
        )
        if keep_maps:
            check_atom_alignment(mol_data[0], mol_data[1])
        return MulticomponentDataset([
            make_dataset(d, args.rxn_mode, args.multi_hot_atom_featurizer_mode, False, args.num_workers)
            for d in mol_data
        ])

    _, rxn_data = make_datapoints(
        smiss=None,
        rxnss=[part["rxn_smiles"].tolist()],
        Y=targets.reshape(-1, 1).astype(float),
        weights=None,
        lt_mask=None,
        gt_mask=None,
        X_d=None,
        V_fss=None,
        E_fss=None,
        V_dss=None,
        molecule_featurizers=None,
        keep_h=args.keep_h,
        add_h=args.add_h,
        ignore_stereo=args.ignore_stereo,
        reorder_atoms=args.reorder_atoms,
        use_cuikmolmaker_featurization=False,
        n_workers=args.num_workers,
    )
    return make_dataset(
        rxn_data[0], args.rxn_mode, args.multi_hot_atom_featurizer_mode, False, args.num_workers
    )


# --------------------------------------------------------------------------------------------
# Initialisation from a checkpoint
# --------------------------------------------------------------------------------------------
# State-dict entries of the output un-scaling transform (mean and scale of the training targets).
OUTPUT_TRANSFORM_PREFIX = "predictor.output_transform."


def resolve_init_checkpoint(source: str | Path) -> tuple[Path, dict[str, Any]]:
    """Find the checkpoint behind --init-from; return (path, entry for meta.json and config.yaml).

    ``source`` is a run directory (the checkpoint named in its meta.json; the run must be
    completed) or a .ckpt file. For a file, the source run is read from ../meta.json when it exists.
    """
    source = Path(source)
    if source.is_dir():
        meta_path = source / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"--init-from {source}: no meta.json in this directory")
        src_meta = json.loads(meta_path.read_text())
        if src_meta.get("status") != "completed":
            raise ValueError(f"--init-from {source}: status is '{src_meta.get('status')}', not 'completed'")
        rel_path = (src_meta.get("checkpoint") or {}).get("path")
        if not rel_path:
            raise ValueError(f"--init-from {source}: meta.json names no checkpoint")
        ckpt = source / rel_path
    elif source.suffix == ".ckpt":
        ckpt = source
        meta_path = source.parent.parent / "meta.json"
        src_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    else:
        raise ValueError(f"--init-from {source}: not a run directory or a .ckpt file")
    if not ckpt.is_file():
        raise FileNotFoundError(f"--init-from {source}: checkpoint file {ckpt} not found "
                                "(checkpoints are not in git)")
    return ckpt, {
        "source": repo_rel(source),
        "checkpoint": repo_rel(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "run_name": src_meta.get("run_name"),
        "data_file": src_meta.get("data_file"),
    }


def init_model_from_checkpoint(model, ckpt_path: str | Path) -> None:
    """Copy every weight of a Chemprop checkpoint into ``model``, in place, except the output
    un-scaling transform, which stays the one fitted on this run's training targets.

    What `chemprop train --checkpoint` (v2.3.1) does: it loads the whole model with
    MPNN.load_from_file, i.e. architecture, weights and also the learning rates of the checkpoint's
    hyperparameters (the --init-lr, --max-lr and --final-lr arguments are ignored), and it scales the
    new targets with the checkpoint's scalers (load_and_use_pretrained_model_scalers) instead of
    fitting new ones. The optimiser and the learning-rate schedule start fresh.
    Same here: the file is read with MPNN.load_from_file, all weights are taken and none is frozen,
    and the optimiser and schedule start fresh. Different here: the model is built from this run's
    config, so its learning rates apply, and the target scaler is fitted on this run's training rows
    (the levels of theory differ in mean and spread; the network works on scaled targets).
    Any missing, unexpected or shape-mismatched entry raises.
    """
    import torch

    from chemprop.models import MPNN

    source = MPNN.load_from_file(ckpt_path, map_location=torch.device("cpu"))
    # Settings that change the model without changing any weight shape.
    for key in ("depth", "undirected"):
        a, b = source.message_passing.hparams.get(key), model.message_passing.hparams.get(key)
        if a != b:
            raise ValueError(f"checkpoint {ckpt_path}: message passing {key} is {a}, this config has {b}")

    def weights(m):
        return {k: v for k, v in m.state_dict().items() if not k.startswith(OUTPUT_TRANSFORM_PREFIX)}

    src, own = weights(source), weights(model)
    missing, unexpected = sorted(own.keys() - src.keys()), sorted(src.keys() - own.keys())
    shapes = [f"{k}: {tuple(src[k].shape)} in the checkpoint, {tuple(own[k].shape)} in the model"
              for k in sorted(own.keys() & src.keys()) if src[k].shape != own[k].shape]
    if missing or unexpected or shapes:
        raise ValueError(f"checkpoint {ckpt_path} does not fit this model: missing {missing}, "
                         f"unexpected {unexpected}, shape mismatch {shapes}")
    kept = {k: v for k, v in model.state_dict().items() if k.startswith(OUTPUT_TRANSFORM_PREFIX)}
    model.load_state_dict({**src, **kept}, strict=True)


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def _epoch_timer_callback():
    from lightning.pytorch.callbacks import Callback

    class EpochTimer(Callback):
        """Wall time per epoch (training + validation), measured on the main process."""

        def __init__(self):
            self.times: dict[int, float] = {}
            self._t0 = None

        def on_train_epoch_start(self, trainer, pl_module):
            self._t0 = time.perf_counter()

        def on_train_epoch_end(self, trainer, pl_module):
            # Lightning runs validation before on_train_epoch_end.
            self.times[trainer.current_epoch] = time.perf_counter() - self._t0

    return EpochTimer()


def predict(trainer, model, dset, args, ckpt_path):
    import torch

    from chemprop.conf import LIGHTNING_26_COMPAT_ARGS
    from chemprop.data import build_dataloader

    # drop_last=False as in chemprop/cli/predict.py: left unset, build_dataloader drops a last batch
    # of one row, and the predictions would be one row short of the rows they belong to.
    loader = build_dataloader(dset, args.batch_size, args.num_workers, shuffle=False, drop_last=False)
    preds = trainer.predict(model, dataloaders=loader, ckpt_path=ckpt_path, **LIGHTNING_26_COMPAT_ARGS)
    return torch.concat(preds, 0).numpy().reshape(-1)


def write_learning_curve(metrics_csv: Path, out_path: Path, epoch_times: dict, y_std: float) -> None:
    raw = pd.read_csv(metrics_csv)
    cols = {}
    if "train_loss_epoch" in raw:
        cols["train_loss"] = raw.dropna(subset=["train_loss_epoch"]).groupby("epoch")["train_loss_epoch"].last()
    if "val_loss" in raw:
        cols["val_loss"] = raw.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].last()
    lc = pd.DataFrame(cols)
    lc.index.name = "epoch"
    lc = lc.reset_index()
    if "val_loss" not in lc:
        lc["val_loss"] = np.nan
    # Losses are MSE on standard-scaled targets; convert val loss to an RMSE in kcal/mol.
    lc["val_rmse_kcal_mol"] = np.sqrt(lc["val_loss"]) * y_std
    lc["epoch_time_s"] = lc["epoch"].map(epoch_times)
    lc.to_csv(out_path, index=False, float_format="%.6g")


def run(
    config_path: Path,
    split_path: Path,
    seed: int,
    data_path: Path,
    runs_dir: Path,
    run_name: str | None = None,
    overrides: dict[str, Any] | None = None,
    init_from: Path | None = None,
) -> Path:
    import torch

    cfg = load_config(config_path)
    overrides = overrides or {}
    if overrides.get("epochs") is not None:
        cfg["chemprop"]["epochs"] = int(overrides["epochs"])
    if overrides.get("num_workers") is not None:
        cfg["hardware"]["num_workers"] = int(overrides["num_workers"])
    if overrides.get("torch_threads") is not None:
        cfg["hardware"]["torch_threads"] = int(overrides["torch_threads"])

    df, split, split_summary = load_reactions_with_split(data_path, split_path)
    check_regime(cfg, split)
    init_ckpt, init_info = resolve_init_checkpoint(init_from) if init_from is not None else (None, None)
    name = run_name or f"{config_path.stem}__{split['name']}__seed{seed}"
    run_dir = exit_if_run_dir_exists(runs_dir, name)

    # Logging to train.log and stderr.
    log_fh = logging.FileHandler(run_dir / "train.log")
    log_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(log_fh)
    root.setLevel(logging.INFO)
    logging.captureWarnings(True)
    import lightning.pytorch  # noqa: F401  (adds its own console handler on import)

    for logger_name in ("lightning", "lightning.pytorch"):
        # Let Lightning messages reach the root handlers (stderr and train.log) exactly once.
        logging.getLogger(logger_name).handlers.clear()
        logging.getLogger(logger_name).propagate = True

    # meta.json is written now with status "running" and finalised as "completed" or "failed",
    # so that a crashed run leaves a trace.
    hw = cfg["hardware"]
    threads = hw["torch_threads"] or os.cpu_count()
    torch.set_num_threads(threads)
    meta = start_meta(seed=seed, split_path=split_path, split=split, data_path=data_path,
                      device=hw["accelerator"])
    meta["run_name"] = name
    meta["config_file"] = repo_rel(config_path)
    meta["split_check"] = split_summary
    meta["hardware"] = {"num_workers": hw["num_workers"], "torch_threads": threads}
    if init_info is not None:
        meta["init_from"] = init_info
    write_json(run_dir / "meta.json", public_meta(meta))
    try:
        _run(cfg, config_path, split_path, split, df, seed, data_path, runs_dir, run_dir, torch, meta,
             init_ckpt)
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


def _run(cfg, config_path, split_path, split, df, seed, data_path, runs_dir, run_dir, torch, meta,
         init_ckpt=None):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    from chemprop.cli.train import build_model, normalize_inputs
    from chemprop.data import build_dataloader
    from chemprop.nn.transforms import UnscaleTransform

    threads = meta["hardware"]["torch_threads"]
    set_seed(seed)

    args = build_chemprop_args(cfg, seed)

    df, sanity_info = apply_sanity_options(df, cfg, seed)
    meta["sanity"] = {k: v for k, v in sanity_info.items() if k != "train_subset_reaction_ids"}
    if "train_subset_reaction_ids" in sanity_info:
        meta["sanity"]["train_subset_n_reactions"] = len(sanity_info["train_subset_reaction_ids"])

    parts = {p: df[df["split"] == p].reset_index(drop=True) for p in ("train", "val", "test")}
    for p in ("train", "val"):
        if parts[p].empty:
            raise ValueError(f"split part '{p}' is empty")
    logger.info("rows: %s", {p: len(v) for p, v in parts.items()})

    # Resolved config (written before training so a crashed run still records it).
    resolved = copy.deepcopy(cfg)
    resolved["run"] = {
        "config_file": repo_rel(config_path),
        "split_file": repo_rel(split_path),
        "data_file": repo_rel(data_path),
        "runs_dir": repo_rel(runs_dir),
        "run_dir": repo_rel(run_dir),
        "seed": seed,
        "data_seed": args.data_seed,
        "pytorch_seed": args.pytorch_seed,
    }
    if init_ckpt is not None:
        resolved["run"]["init_from"] = dict(meta["init_from"])
    resolved["hardware"]["torch_threads"] = threads
    resolved["chemprop_namespace"] = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in sorted(vars(args).items())
        if isinstance(v, (str, int, float, bool, list, type(None), Path))
    }
    write_yaml(run_dir / "config.yaml", resolved)

    # Featurisation (RDKit parsing + graphs, cached like the CLI does).
    representation = cfg["model"]["representation"]
    t0 = time.perf_counter()
    train_dset = make_reaction_dataset(parts["train"], parts["train"]["target"].to_numpy(), args, representation)
    val_dset = make_reaction_dataset(parts["val"], parts["val"]["barrier"].to_numpy(), args, representation)
    test_dset = (
        make_reaction_dataset(parts["test"], parts["test"]["barrier"].to_numpy(), args, representation)
        if not parts["test"].empty
        else None
    )
    input_transforms = normalize_inputs(train_dset, val_dset, args)
    output_scaler = train_dset.normalize_targets()  # fit on train only
    val_dset.normalize_targets(output_scaler)
    output_transform = UnscaleTransform.from_standard_scaler(output_scaler)
    y_mean, y_std = float(output_scaler.mean_[0]), float(output_scaler.scale_[0])
    logger.info("train target scaler: mean=%.4f std=%.4f kcal/mol", y_mean, y_std)
    if not args.no_cache:
        # A multicomponent dataset has no cache switch of its own; its parts are cached instead
        # (this only saves time, the graphs are the same).
        for dset in (train_dset, val_dset):
            for part_dset in getattr(dset, "datasets", [dset]):
                part_dset.cache = True
    t_feat = time.perf_counter() - t0
    logger.info("featurisation time: %.2f s", t_feat)

    train_loader = build_dataloader(
        train_dset, args.batch_size, args.num_workers, seed=args.data_seed, drop_last=args.batch_norm
    )
    val_loader = build_dataloader(
        val_dset, args.batch_size, args.num_workers, shuffle=False, drop_last=args.batch_norm
    )

    torch.manual_seed(args.pytorch_seed)  # as in chemprop.cli.train.train_model
    if representation == "mapped_difference":
        from mapped_difference import build_mapped_difference_model

        model = build_mapped_difference_model(args, train_dset, output_transform, input_transforms)
    else:
        model = build_model(args, train_dset, output_transform, input_transforms)
    if init_ckpt is not None:
        init_model_from_checkpoint(model, init_ckpt)
        logger.info("weights initialised from %s", meta["init_from"]["checkpoint"])
    logger.info("model:\n%s", model)
    meta["n_parameters"] = int(sum(p.numel() for p in model.parameters()))

    tracking = args.tracking_metric
    if tracking != "val_loss":
        raise ValueError("only tracking_metric=val_loss is supported")
    ckpt_dir = run_dir / "checkpoints"
    if cfg["training"]["checkpoint_selection"] == "best_val_loss":
        checkpointing = ModelCheckpoint(
            ckpt_dir,
            "best-epoch={epoch}-val_loss={val_loss:.4f}",
            monitor=tracking,
            mode="min",
            save_top_k=1,
            save_last=False,
            auto_insert_metric_name=False,
        )
    else:
        checkpointing = ModelCheckpoint(
            ckpt_dir, "last-epoch={epoch}", monitor=None, save_top_k=1, save_last=False,
            auto_insert_metric_name=False, save_on_train_epoch_end=True,
        )
    patience = args.patience if args.patience is not None else args.epochs
    early_stopping = EarlyStopping(tracking, patience=patience, mode="min", min_delta=args.min_delta)
    timer = _epoch_timer_callback()
    csv_logger = CSVLogger(run_dir, name="trainer_logs", version="")

    trainer = pl.Trainer(
        logger=csv_logger,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator=args.accelerator,
        devices=args.devices,
        max_epochs=args.epochs,
        callbacks=[checkpointing, early_stopping, timer],
        gradient_clip_val=args.grad_clip,
        deterministic=True,
        check_val_every_n_epoch=cfg["training"]["val_check_every_n_epochs"],
        log_every_n_steps=1,
    )
    t_fit0 = time.perf_counter()
    trainer.fit(model, train_loader, val_loader)
    t_fit = time.perf_counter() - t_fit0

    # With monitor=None (checkpoint_selection=last) ModelCheckpoint keeps the latest epoch, which
    # it also reports as best_model_path.
    best_path = checkpointing.best_model_path
    logger.info("checkpoint used for predictions: %s", best_path)

    # Predictions (unscaled, kcal/mol): the model applies the inverse target scaling in eval mode.
    pred_frames = []
    to_predict = []
    if cfg["sanity"]["predict_train"]:
        to_predict.append(("train", parts["train"], train_dset))
    to_predict.append(("val", parts["val"], val_dset))
    if test_dset is not None:
        to_predict.append(("test", parts["test"], test_dset))
    for label, part, dset in to_predict:
        yhat = predict(trainer, model, dset, args, best_path)
        frame = part[["row_id", "reaction_id", "family", "rxn_type", "direction"]].copy()
        # 'true' is the real barrier; with shuffle_labels the model was trained on permuted
        # targets, but metrics are always against the real barrier.
        frame["true"] = part["barrier"].to_numpy()
        frame["predicted"] = yhat
        frame["split"] = label
        frame["seed"] = seed
        pred_frames.append(frame)
    pred = pd.concat(pred_frames, ignore_index=True)[PREDICTION_COLUMNS]
    pred.to_csv(run_dir / "predictions.csv", index=False, float_format="%.6f")

    from evaluate import evaluate_file

    evaluate_file(run_dir)

    write_learning_curve(run_dir / "trainer_logs" / "metrics.csv", run_dir / "learning_curve.csv", timer.times, y_std)

    epoch_times = [timer.times[k] for k in sorted(timer.times)]
    meta["timing"] = {
        "featurisation_s": round(t_feat, 3),
        "fit_s": round(t_fit, 3),
        "epochs_run": len(epoch_times),
        "epoch_time_s": [round(t, 3) for t in epoch_times],
        "mean_epoch_time_s": round(float(np.mean(epoch_times)), 3) if epoch_times else None,
        "mean_epoch_time_after_first_s": round(float(np.mean(epoch_times[1:])), 3) if len(epoch_times) > 1 else None,
    }
    meta["checkpoint"] = {
        "selection": cfg["training"]["checkpoint_selection"],
        "path": os.path.relpath(best_path, run_dir) if best_path else None,
        "best_val_loss_scaled_mse": float(checkpointing.best_model_score) if checkpointing.best_model_score is not None else None,
    }
    meta["target_scaler"] = {"mean_kcal_mol": y_mean, "std_kcal_mol": y_std}
    meta["n_rows"] = {p: int(len(v)) for p, v in parts.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train one Chemprop model")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override chemprop.epochs")
    ap.add_argument("--num-workers", type=int, default=None, help="override hardware.num_workers")
    ap.add_argument("--torch-threads", type=int, default=None, help="override hardware.torch_threads")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="start from the weights of this run directory (its best checkpoint) or .ckpt file")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_dir = run(
        a.config,
        a.split,
        a.seed,
        a.data,
        a.runs_dir,
        a.run_name,
        overrides={"epochs": a.epochs, "num_workers": a.num_workers, "torch_threads": a.torch_threads},
        init_from=a.init_from,
    )
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
