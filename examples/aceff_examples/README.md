# AceFF


Pretrained AceFF models are available for use with TensorNet.

The models can be downloaded from HuggingFace https://huggingface.co/collections/Acellera/aceff-machine-learning-potentials

They can be used stand-alone with TensorNet:
```python
import torch
from tensornet.models.model import load_model
from huggingface_hub import hf_hub_download

model_file_path = hf_hub_download(
    repo_id="Acellera/AceFF-2.0",
    filename="aceff_v2.0.ckpt"
)

model = load_model(model_file_path, derivative=True)

z = torch.tensor([8, 1, 1], dtype=torch.long)  # water
pos = torch.tensor([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
batch = torch.zeros(3, dtype=torch.long)
q = torch.zeros(1)  # total charge of each molecule, needed by AceFF-2 models
energy, forces = model(z, pos, batch, q=q)

```

## ASE calculator
They can also be used with the TensorNet ASE calculator

```python
from ase.build import molecule
from tensornet.calculators import TensorNetCalculator
from huggingface_hub import hf_hub_download

model_file_path = hf_hub_download(
    repo_id="Acellera/AceFF-2.0",
    filename="aceff_v2.0.ckpt"
)

calc  = TensorNetCalculator(model_file_path, device='cuda')

atoms = molecule('C2H6')
atoms.calc = calc

# The total molecular charge must be set 
atoms.info['charge'] = 0

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```


See the example python scripts in this folder for more information.


