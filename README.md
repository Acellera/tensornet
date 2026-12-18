<h1 align="center">TensorNet</h1>

<p align="center">
  <b>Neural network potentials for molecular simulations</b>
</p>

<p align="center">
  <a href="https://github.com/Acellera/tensornet/actions/workflows/workflow.yml"><img src="https://github.com/Acellera/tensornet/actions/workflows/workflow.yml/badge.svg" alt="CI/CD"></a>
  <a href="https://acellera.github.io/tensornet/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg" alt="Documentation"></a>
  <a href="https://huggingface.co/Acellera"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20models-AceFF-yellow.svg" alt="Pretrained models on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg" alt="Platforms: Linux, macOS and Windows">
</p>

TensorNet provides state-of-the-art neural network potentials (NNPs) based on the [TensorNet](https://arxiv.org/abs/2306.06482) and [TensorNet2](https://arxiv.org/abs/2601.00581) architectures, and a mechanism to train them. It is integrated with GPU-accelerated molecular dynamics codes like [ACEMD](https://www.acellera.com/products/molecular-dynamics-software-gpu-acemd/), [OpenMM](https://www.openmm.org) and [TorchMD](https://github.com/torchmd/torchmd), and exposes its NNPs as [PyTorch](https://pytorch.org) modules.

TensorNet is based on [TorchMD-Net](https://github.com/torchmd/torchmd-net).

## Installation

Install TensorNet from PyPI:

```sh
pip install acellera-tensornet
```

Or install it from source:

```sh
git clone https://github.com/Acellera/tensornet.git
cd tensornet
pip install -e .
```

As TensorNet depends on PyTorch, you may need to point pip to the PyTorch index that matches your CUDA version, as described in the [PyTorch instructions](https://pytorch.org/get-started/locally/). For example, for CUDA 12.6:

```sh
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu126
```

Other options are `cu118`, `cu128`, `cu130` and `cpu`. Keep in mind that the `cpu` versions are orders of magnitude slower than CUDA builds and should only be used for testing.

## Pretrained models (AceFF)

Acellera publishes pretrained models, the [AceFF family](https://huggingface.co/Acellera), on Hugging Face. AceFF-2 models use TensorNet2 and AceFF-1 models use TensorNet.

| Model | Checkpoint | Notes | License |
|-------|------------|-------|---------|
| [AceFF-2.0](https://huggingface.co/Acellera/AceFF-2.0) | `aceff_v2.0.ckpt` | Small drug-like molecules, charged molecules supported | Apache 2.0 |
| [AceFF-2-OMOL](https://huggingface.co/Acellera/AceFF-2-OMOL) | `aceff_v2_omol.ckpt` | Trained on the public OMol25 dataset, adds Na and K | CC BY-ND 4.0 |
| [AceFF-1.1](https://huggingface.co/Acellera/AceFF-1.1), [AceFF-1.0](https://huggingface.co/Acellera/AceFF-1.0) | `aceff_v1.1.ckpt`, `aceff_v1.0.ckpt` | Previous generation (TensorNet) | see model card |

Check each model card for the supported elements and intended use. The examples below need `huggingface_hub` (`pip install huggingface_hub`).

### With `load_model`

```python
import torch
from huggingface_hub import hf_hub_download
from tensornet.models.model import load_model

model_file_path = hf_hub_download(repo_id="Acellera/AceFF-2.0", filename="aceff_v2.0.ckpt")
model = load_model(model_file_path, derivative=True)

z = torch.tensor([8, 1, 1])  # water
pos = torch.tensor([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
batch = torch.zeros(3, dtype=torch.long)
q = torch.zeros(1)  # total charge of each molecule
energy, forces = model(z, pos, batch, q=q)
```

### With the ASE calculator

```python
from ase.io import read
from huggingface_hub import hf_hub_download
from tensornet.calculators import TensorNetCalculator

model_file_path = hf_hub_download(repo_id="Acellera/AceFF-2.0", filename="aceff_v2.0.ckpt")
atoms = read("caffeine.pdb")
atoms.calc = TensorNetCalculator(model_file_path, device="cuda")
atoms.info["charge"] = 0  # the total charge must be set
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

More examples, including periodic systems, batched minimization and MD, are in [examples/aceff_examples](https://github.com/Acellera/tensornet/tree/main/examples/aceff_examples).

### Older checkpoints (`compatibility_load`)

Checkpoints trained with older versions of the code used a different internal tensor layout (`[N, F, 3, 3]` instead of the current `[N, 3, 3, F]`). `load_model` detects these checkpoints (they contain a `check_errors` key in their saved hyper-parameters) and remaps the affected weights automatically, emitting a `UserWarning`. AceFF-1.0, AceFF-1.1 and AceFF-2.0 are old-format checkpoints and are handled this way; AceFF-2-OMOL already uses the new layout.

To override the automatic detection, pass `compatibility_load=True` (force the remap) or `compatibility_load=False` (skip it) to `load_model` or `TensorNetCalculator`.

To load models you trained yourself, see [here](https://github.com/Acellera/tensornet/tree/main/examples#loading-checkpoints).

## Training
Specifying training arguments can either be done via a configuration yaml file or through command line arguments directly. Several examples of architectural and training specifications for some models and datasets can be found in [examples/](https://github.com/Acellera/tensornet/tree/main/examples). Note that if a parameter is present both in the yaml file and the command line, the command line version takes precedence.
GPUs can be selected by setting the `CUDA_VISIBLE_DEVICES` environment variable. Otherwise, the argument `--ngpus` can be used to select the number of GPUs to train on (-1, the default, uses all available GPUs or the ones specified in `CUDA_VISIBLE_DEVICES`). Keep in mind that the [GPU ID reported by nvidia-smi might not be the same as the one `CUDA_VISIBLE_DEVICES` uses](https://stackoverflow.com/questions/26123252/inconsistency-of-ids-between-nvidia-smi-l-and-cudevicegetname).  
For example, to train TensorNet on the QM9 dataset with the architectural and training hyperparameters in `examples/TensorNet-QM9.yaml`, one can run from the root of the repository:
```shell
mkdir output
CUDA_VISIBLE_DEVICES=0 tensornet-train --conf examples/TensorNet-QM9.yaml --log-dir output/
``` 
Run `tensornet-train --help` to see all available options and their descriptions.

To train on your own data, use the `Custom` or `HDF5` datasets, or write a new dataset class (see [DEVELOPER.md](DEVELOPER.md#creating-a-new-dataset)).

### Multi-node training

In order to train models on multiple nodes some environment variables have to be set, which provide all necessary information to PyTorch Lightning. In the following we provide an example bash script to start training on two machines with two GPUs each. The script has to be started once on each node. Once `tensornet-train` is started on all nodes, a network connection between the nodes will be established using NCCL.

In addition to the environment variables the argument `--num-nodes` has to be specified with the number of nodes involved during training.

```shell
export NODE_RANK=0
export MASTER_ADDR=hostname1
export MASTER_PORT=12910

mkdir -p output
CUDA_VISIBLE_DEVICES=0,1 tensornet-train --conf examples/TensorNet-QM9.yaml --num-nodes 2 --log-dir output/
```

- `NODE_RANK` : Integer indicating the node index. Must be `0` for the main node and incremented by one for each additional node.
- `MASTER_ADDR` : Hostname or IP address of the main node. The same for all involved nodes.
- `MASTER_PORT` : A free network port for communication between nodes. PyTorch Lightning suggests port `12910` as a default.


#### Known limitations
- Due to the way PyTorch Lightning calculates the number of required DDP processes, all nodes must use the same number of GPUs. Otherwise training will not start or crash.
- We observe a 50x decrease in performance when mixing nodes with different GPU architectures (tested with RTX 2080 Ti and RTX 3090).
- Some CUDA systems might hang during a multi-GPU parallel training. Try `export NCCL_P2P_DISABLE=1`, which disables direct peer to peer GPU communication.


## Available architectures

- [TensorNet](https://arxiv.org/abs/2306.06482), `model: tensornet` in a configuration file
- [TensorNet2](https://arxiv.org/abs/2601.00581), `model: tensornet2` in a configuration file

## Documentation

Documentation is available at https://acellera.github.io/tensornet/. To build it locally from [docs/source](docs/source):

```bash
pip install -r docs/requirements.txt
make -C docs html
```

then open `docs/build/html/index.html`.

## Migrating from TorchMD-Net

TensorNet started from [TorchMD-Net](https://github.com/torchmd/torchmd-net). If you are coming from it:

- The package is imported as `tensornet` instead of `torchmdnet` (for example `from tensornet.models.model import load_model`).
- The training command is `tensornet-train` instead of `torchmd-train`.
- `TorchMD_Net` is now `TensorNetModel` and `TMDNETCalculator` is now `TensorNetCalculator`. The old names still work.
- The Equivariant Transformer, Transformer and Graph Network models have been removed. Only `tensornet` and `tensornet2` are available.
- Configuration files and checkpoints that contain options of the removed models (`aggr`, `neighbor_embedding`, `num_heads`, `attn_activation`, `distance_influence`, `vector_cutoff`, `check_errors`) still load. These options are ignored with a warning.
- The checkpoint format has not changed, so existing TensorNet and TensorNet2 checkpoints load with `load_model` as before.

## Cite

If you use TensorNet in your research, please cite the following papers:

#### TensorNet2 and AceFF-2.0

```bibtex
@misc{farr2026aceff2,
  title={AceFF: A State-of-the-Art Machine Learning Potential for Small Molecules},
  author={Stephen E. Farr and Stefan Doerr and Antonio Mirarchi and Alireza Moradzadeh and Francesc Sabanes Zariquiey and Saee Paliwal and Gianni De Fabritiis},
  year={2026},
  eprint={2601.00581},
  archivePrefix={arXiv},
  primaryClass={physics.chem-ph},
  url={https://arxiv.org/abs/2601.00581},
}
```

#### TensorNet

```bibtex
@inproceedings{simeon2023tensornet,
  title={TensorNet: Cartesian Tensor Representations for Efficient Learning of Molecular Potentials},
  author={Guillem Simeon and Gianni De Fabritiis},
  booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
  year={2023},
  url={https://openreview.net/forum?id=BEHlPdBZ2e},
}
```

#### TorchMD-Net 2.0

```bibtex
@misc{pelaez2024torchmdnet,
  title={TorchMD-Net 2.0: Fast Neural Network Potentials for Molecular Simulations},
  author={Raul P. Pelaez and Guillem Simeon and Raimondas Galvelis and Antonio Mirarchi and Peter Eastman and Stefan Doerr and Philipp Thölke and Thomas E. Markland and Gianni De Fabritiis},
  year={2024},
  eprint={2402.17660},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2402.17660},
}
```

## Contributing

See [DEVELOPER.md](DEVELOPER.md) for how to add a new architecture, dataset or prior, the code style and how to run the tests.
