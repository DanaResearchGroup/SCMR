"""End-to-end run on synthetic geometries, and the comparison script."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

import train_3d
from paths import GEOMETRY_DIR, REPO_ROOT

FIXTURES = REPO_ROOT / "baseline" / "tests" / "data"
DATA, SPLIT = FIXTURES / "tiny_reactions.csv", FIXTURES / "tiny_split.json"


@pytest.fixture(scope="module")
def geometries(tmp_path_factory):
    """Random but valid geometries; the last test reaction has none."""
    rng = np.random.default_rng(0)
    split = json.loads(SPLIT.read_text())
    ids = sorted({r for p in ("train", "val", "test") for r in split[p]} - {split["test"][-1]})
    sizes = rng.integers(4, 9, len(ids))
    n = int(sizes.sum())
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)]) * 1.3
    geo = {k: (np.concatenate([grid[rng.permutation(27)[:s]] for s in sizes])
               + rng.normal(scale=0.1, size=(n, 3))).astype(np.float32)
           for k in ("r_dft", "p_dft", "ts_dft", "r_rdkit", "p_rdkit")}
    path = tmp_path_factory.mktemp("geo") / "geometries.npz"
    np.savez(path, reaction_id=np.array(ids), start=np.concatenate([[0], np.cumsum(sizes)]),
             z=rng.choice([1, 6, 7, 8], n), frag_r=np.zeros(n, np.int8), frag_p=np.zeros(n, np.int8),
             **geo)
    return path


def small_config(tmp_path, name):
    cfg = yaml.safe_load((GEOMETRY_DIR / "configs" / f"{name}_random.yaml").read_text())
    cfg["network"].update(dim=8, n_layers=1, ffn_hidden_dim=8)
    path = tmp_path / f"{name}_random.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("name", ["geo_rdkit", "geo_dft", "geo_dft_ts"])
def test_run_writes_the_shared_file_set(tmp_path, geometries, name):
    args = (small_config(tmp_path, name), SPLIT, 0, DATA)
    kw = dict(geometries_path=geometries, device="cpu", overrides={"epochs": 3, "torch_threads": 1})
    a = train_3d.run(*args, tmp_path / "a", **kw)
    for f in ("config.yaml", "meta.json", "predictions.csv", "metrics.json", "learning_curve.csv"):
        assert (a / f).is_file(), f
    meta = json.loads((a / "meta.json").read_text())
    assert meta["status"] == "completed" and meta["device"] == "cpu"
    assert meta["n_reactions_without_geometry"] == {"train": 0, "val": 0, "test": 1}
    pred = pd.read_csv(a / "predictions.csv")
    split = json.loads(SPLIT.read_text())
    assert (pred["split"] == "test").sum() == 2 * (len(split["test"]) - 1)
    truth = pd.read_csv(DATA).set_index("row_id")["barrier"]
    np.testing.assert_allclose(pred["true"], truth.loc[pred["row_id"]], atol=1e-5)
    assert len(pd.read_csv(a / "learning_curve.csv")) == 3
    b = train_3d.run(*args, tmp_path / "b", **kw)
    np.testing.assert_allclose(pd.read_csv(b / "predictions.csv")["predicted"], pred["predicted"],
                               atol=1e-4)  # same seed, same result


def test_sanity_options(tmp_path, geometries):
    path = small_config(tmp_path, "geo_dft")
    cfg = yaml.safe_load(path.read_text())
    cfg["sanity"] = {"train_subset_n": 5, "predict_train": True, "val_every": 2}
    path.write_text(yaml.safe_dump(cfg))
    out = train_3d.run(path, SPLIT, 0, DATA, tmp_path / "runs", geometries_path=geometries,
                       device="cpu", overrides={"epochs": 5, "torch_threads": 1})
    pred = pd.read_csv(out / "predictions.csv")
    assert (pred["split"] == "train").sum() == 10
    lc = pd.read_csv(out / "learning_curve.csv")
    assert lc["val_loss"].notna().tolist() == [False, True, False, True, True]


def test_cuda_request_without_a_gpu_stops():
    import torch

    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    with pytest.raises(SystemExit):
        train_3d.resolve_device("cuda")


def _runs(tmp_path, shift):
    """Two models on 23 types and 5 random splits; ``b`` is worse by ``shift``."""
    rng = np.random.default_rng(0)
    for model, extra in (("a", 0.0), ("b", shift)):
        for regime, folds in (("loto", range(23)), ("random", range(5))):
            for k in folds:
                split = f"{regime}_T{k:02d}_seed0" if regime == "loto" else f"random_seed{k}"
                d = tmp_path / model / f"{model}_{regime}__{split}__seed0"
                d.mkdir(parents=True)
                (d / "meta.json").write_text(json.dumps({
                    "status": "completed", "split_regime": regime, "split_name": split, "seed": 0,
                    "test_type": f"T{k:02d}" if regime == "loto" else None}))
                err = 5 + extra + rng.normal(scale=0.1, size=20)
                rows = [f"r{k}_{i}" for i in range(20)]
                if model == "a":  # a reaction without geometry
                    rows, err = rows[1:], err[1:]
                pd.DataFrame({"row_id": rows, "true": 0.0, "predicted": err, "split": "test"}).to_csv(
                    d / "predictions.csv", index=False)
    return {m: tmp_path / m for m in ("a", "b")}


@pytest.mark.parametrize("shift,expected", [(1.0, "better"), (0.2, "no detectable difference")])
def test_decision_rule(tmp_path, monkeypatch, shift, expected):
    monkeypatch.syspath_prepend(str(GEOMETRY_DIR / "analysis"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("geo_compare", GEOMETRY_DIR / "analysis" / "compare.py")
    cmp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp)
    rows = cmp.load(_runs(tmp_path, shift))
    c = cmp.compare(rows, "a", "b")
    assert len(cmp.paired(rows, "random", "a", "b")) == 5 * 19  # common rows only
    assert cmp.verdict(c["loto"]) == cmp.verdict(c["random"]) == expected
    partial = cmp.compare(rows[rows["fold"] != "T03"], "a", "b")
    assert cmp.verdict(partial["loto"]) == "incomplete, no verdict"
