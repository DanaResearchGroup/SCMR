"""train.predict returns one value per row, also when the last batch holds a single row."""

import pandas as pd
import pytest

import train


class _Trainer:
    """Stands in for the Lightning trainer: one value per row of every batch the loader delivers."""

    def predict(self, model, dataloaders, ckpt_path=None, **kwargs):
        import torch

        return [torch.zeros(len(batch.Y), 1) for batch in dataloaders]


@pytest.mark.parametrize("n_rows", [64, 65, 66])
def test_predict_keeps_every_row(tiny_data, n_rows):
    cfg = train.load_config(train.Path(__file__).resolve().parents[2] / "baseline/configs/cgr_random.yaml")
    args = train.build_chemprop_args(cfg, seed=0)
    assert args.batch_size == 64
    part = pd.read_csv(tiny_data).head(n_rows)
    dset = train.make_reaction_dataset(part, part["barrier"].to_numpy(), args)
    yhat = train.predict(_Trainer(), None, dset, args, None)
    assert len(yhat) == n_rows
