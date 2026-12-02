# Developer guide

## Implementing a new architecture

To implement a new architecture, you need to follow these steps:

**1.** Create a new class in `tensornet.models` that inherits from `torch.nn.Module`. Follow TensorNet (`tensornet.models.tensornet`) as a template. This is a minimum implementation of a model:

```python
class MyModule(nn.Module):
    def __init__(self, parameter1, parameter2):
        super(MyModule, self).__init__()
        # Define your model here
        self.layer1 = nn.Linear(10, 10)
        ...
        # Initialize your model parameters here
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize your model parameters here
        nn.init.xavier_uniform_(self.layer1.weight)
        ...

    def forward(
        self,
        z: Tensor,  # Atomic numbers, shape (n_atoms, 1)
        pos: Tensor,  # Atomic positions, shape (n_atoms, 3)
        batch: Tensor,  # Batch vector, shape (n_atoms, 1). All atoms in the same molecule have the same value and are contiguous.
        q: Optional[Tensor] = None,  # Atomic charges, shape (n_atoms, 1)
        s: Optional[Tensor] = None,  # Atomic spins, shape (n_atoms, 1)
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Define your forward pass here
        scalar_features = ...
        vector_features = ...
        # Return the scalar and vector features, as well as the atomic numbers, positions and batch vector
        return scalar_features, vector_features, z, pos, batch
```

**2.** Add the model name to the `__all_models__` list in `tensornet/models/__init__.py`. This makes it available in `tensornet-train` and makes the tests pick it up.

**3.** Tell `tensornet.models.model.create_model` how to initialize your module by adding a new entry, for instance:

```python
    elif args["model"] == "mymodule":
        from tensornet.models.mymodule import MyModule

        representation_model = MyModule(
            parameter1=args["parameter1"],
            parameter2=args["parameter2"],
            **shared_args,  # Arguments typically shared by all models
        )
```

**4.** Add any new parameters required to initialize your module to `tensornet.scripts.train.get_argparse`. For instance:

```python
    parser.add_argument('--parameter1', type=int, default=32, help='Parameter1 required by MyModule')
```

**5.** Add an example configuration file to `examples/` that uses your model.

**6.** The tests build every model from `examples/TensorNet-QM9.yaml` (see `tests/utils.py::load_example_args`). If your model needs parameters that are not in that file, make `load_example_args` use your configuration file for your model. For instance:

```python
    if config_file is None:
        if model_name == "mymodule":
            config_file = join(dirname(dirname(__file__)), "examples", "MyModule-QM9.yaml")
        else:
            config_file = join(dirname(dirname(__file__)), "examples", "TensorNet-QM9.yaml")
```

At this point, if your module is missing some feature the tests will let you know, and you can add it. If you add a new feature to the package, please add a test for it.

## Creating a new dataset
If you want to train on custom data, first have a look at `tensornet.datasets.Custom`, which provides functionalities for 
loading a NumPy dataset consisting of atom types and coordinates, as well as energies, forces or both as the labels.
Alternatively, you can implement a custom class according to the torch-geometric way of implementing a dataset. That is, 
derive the `Dataset` or `InMemoryDataset` class and implement the necessary functions (more info [here](https://pytorch-geometric.readthedocs.io/en/latest/notes/create_dataset.html#creating-your-own-datasets)). The dataset must return torch-geometric `Data` 
objects, containing at least the keys `z` (atom types) and `pos` (atomic coordinates), as well as `y` (label), `neg_dy` (negative derivative of the label w.r.t atom coordinates) or both.

## Custom prior models
In addition to implementing a custom dataset class, it is also possible to add a custom prior model to the model. This can be
done by implementing a new prior model class in `tensornet.priors` and adding the argument `--prior-model <PriorModelName>`.
As an example, have a look at `tensornet.priors.Atomref`.

## Code style

We use [black](https://black.readthedocs.io/en/stable/). Please run `black` on your modified files before committing.  

## Testing

To run the tests, install the package and run `pytest` in the root directory of the repository. Tests are a good source of knowledge on how to use the different components of the package.  

Some tests are skipped unless extra conditions are met:

- The AceFF tests in `tests/test_calculator.py` need `huggingface_hub` and download the AceFF-2.0 checkpoint.
- The training tests in `tests/test_module.py` only run with `LONG_TRAIN=true`.
- CUDA tests are skipped when no GPU is available.
