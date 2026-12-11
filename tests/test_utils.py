# Copyright Universitat Pompeu Fabra (https://www.compscience.org) and Acellera (https://www.acellera.com) 2020-2026
# Distributed under the MIT License.
# (See accompanying file README.md file or copy at http://opensource.org/licenses/MIT)

from os.path import join, exists
from pytest import mark, raises, warns
import torch
from tensornet.utils import make_splits


def sum_lengths(*args):
    return sum(map(len, args))


def test_make_splits_outputs():
    result = make_splits(100, 0.7, 0.2, 0.1, 1234)
    assert len(result) == 3
    assert isinstance(result[0], torch.Tensor)
    assert isinstance(result[1], torch.Tensor)
    assert isinstance(result[2], torch.Tensor)
    assert len(result[0]) == 70
    assert len(result[1]) == 20
    assert len(result[2]) == 10
    assert sum_lengths(*result) == len(torch.unique(torch.cat(result)))
    assert max(map(max, result)) == 99
    assert min(map(min, result)) == 0


@mark.parametrize("dset_len", [5, 1000])
@mark.parametrize("ratio1", [0.0, 0.3])
@mark.parametrize("ratio2", [0.0, 0.3])
@mark.parametrize("ratio3", [0.0, 0.3])
def test_make_splits_ratios(dset_len, ratio1, ratio2, ratio3):
    train, val, test = make_splits(dset_len, ratio1, ratio2, ratio3, 1234)
    assert sum_lengths(train, val, test) <= dset_len
    assert len(train) == round(ratio1 * dset_len)
    assert len(val) == round(ratio2 * dset_len)
    # simply multiplying and rounding ratios can lead to values larger than dset_len,
    # which make_splits should account for by removing one sample from the test set
    if (
        round(ratio1 * dset_len) + round(ratio2 * dset_len) + round(ratio3 * dset_len)
        > dset_len
    ):
        assert len(test) == round(ratio3 * dset_len) - 1
    else:
        assert len(test) == round(ratio3 * dset_len)


def test_make_splits_sizes():
    assert sum_lengths(*make_splits(100, 70, 20, 10, 1234)) == 100
    assert sum_lengths(*make_splits(100, 70, 20, None, 1234)) == 100
    assert sum_lengths(*make_splits(100, 70, None, 10, 1234)) == 100
    assert sum_lengths(*make_splits(100, None, 20, 10, 1234)) == 100
    assert sum_lengths(*make_splits(100, 70, 20, 0.1, 1234)) == 100
    assert sum_lengths(*make_splits(100, 70, 20, 0.05, 1234)) == 95


def test_make_splits_save_load(tmpdir):
    path = join(tmpdir, "splits.npz")
    train, val, test = make_splits(100, 0.7, 0.2, 0.1, 1234, filename=path)
    assert exists(path)
    trainl, vall, testl = make_splits(None, None, None, None, None, splits=path)
    assert (train == trainl).all() and (val == vall).all() and (test == testl).all()


def test_make_splits_order():
    train, val, test = make_splits(
        100, 0.7, 0.2, 0.1, 1234, order=torch.arange(100, 0, -1, dtype=torch.int)
    )
    assert (train == torch.arange(100, 30, -1, dtype=torch.int)).all()
    assert (val == torch.arange(30, 10, -1, dtype=torch.int)).all()
    assert (test == torch.arange(10, 0, -1, dtype=torch.int)).all()


def test_make_splits_errors():
    with raises(AssertionError):
        make_splits(100, 0.5, 0.5, 0.5, 1234)
    with raises(AssertionError):
        make_splits(100, 50, 50, 50, 1234)
    with raises(AssertionError):
        make_splits(100, None, None, 5, 1234)
    with raises(AssertionError):
        make_splits(100, 60, 60, None, 1234)


def test_removed_args_are_ignored(tmpdir):
    from tensornet.scripts.train import get_argparse

    conf = join(tmpdir, "conf.yaml")
    with open(conf, "w") as f:
        f.write("model: tensornet\naggr: add\nnum_heads: 8\n")
    args = get_argparse().parse_args(["--conf", conf])
    assert args.model == "tensornet"
    assert not hasattr(args, "aggr")
    assert not hasattr(args, "num_heads")

    with open(conf, "w") as f:
        f.write("model: tensornet\nnot_an_argument: 1\n")
    with raises(ValueError):
        get_argparse().parse_args(["--conf", conf])


def test_old_tensornet2_checkpoint_gets_q_dim_0(tmpdir):
    from tensornet.scripts.train import get_argparse

    ckpt = join(tmpdir, "model.ckpt")
    hparams = join(tmpdir, "hparams.yaml")

    # saved before --q-dim existed: falls back to the q_dim it was trained with
    with open(hparams, "w") as f:
        f.write("model: tensornet2\n")
    with warns(UserWarning, match="q_dim=0"):
        args = get_argparse().parse_args(["--load-model", ckpt])
    assert args.q_dim == 0

    # q_dim saved in the checkpoint is used as is
    with open(hparams, "w") as f:
        f.write("model: tensornet2\nq_dim: 16\n")
    assert get_argparse().parse_args(["--load-model", ckpt]).q_dim == 16

    # an explicit --q-dim after --load-model still wins
    with open(hparams, "w") as f:
        f.write("model: tensornet2\n")
    with warns(UserWarning):
        args = get_argparse().parse_args(["--load-model", ckpt, "--q-dim", "8"])
    assert args.q_dim == 8

    # TensorNet checkpoints are not touched
    with open(hparams, "w") as f:
        f.write("model: tensornet\n")
    assert get_argparse().parse_args(["--load-model", ckpt]).q_dim == 16
