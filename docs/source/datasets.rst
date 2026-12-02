.. _datasets:

Datasets
========
.. toctree::
   :maxdepth: 3



Using a Dataset
---------------

There are two ways of using a dataset in TensorNet, depending on whether you are using the Python API (for instance to run inferences) or the command line interface (for training).

Via a configuration file
~~~~~~~~~~~~~~~~~~~~~~~~

You can make use of any of the available datasets via the :ref:`configuration file <configuration-file>` if you are using the :ref:`tensornet-train utility <tensornet-train>`.
Take a look at one of the example configuration files. As an example lets set up the :py:mod:`QM9` dataset, which allows for an additional argument ``label`` specifying the subset to be provided. The part of the yaml configuration file for the dataset would look like this:

.. code:: yaml

   dataset: QM9
   dataset_arg:
     label: energy_U0



Via the Python API
~~~~~~~~~~~~~~~~~~

TensorNet datasets are inherited from `torch Geometric datasets <https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_dataset.html>`_, you may use them whenever the PyTorch Geometric datasets are used. For instance, to load the QM9 dataset, you may use the following code:

.. code:: python

   from tensornet.datasets import QM9
   from tensornet.data import DataModule
   dataset = QM9(root='data', label='energy_U0')
   
   print(dataset[0])
   print(len(dataset))
   # Some arbitrary parameters for the DataModule
   params = {'batch_size': 32,
	     'inference_batch_size': 32,
             'num_workers': 4,
	     'train_size': 0.8,
	     'val_size': 0.1,
	     'test_size': 0.1,
	     'seed': 42,
	     'log_dir': 'logs',
	     'splits': None,
	     'standardize': False,}
   
   dataloader = DataModule(params, dataset)
   dataloader.prepare_data()
   dataloader.setup("fit")

   # You can use this directly with PyTorch Lightning
   # trainer.fit(model, dataloader)

   
.. _adding-a-new-dataset:

Adding a new Dataset
--------------------

If you want to train on custom data, first have a look at :py:mod:`tensornet.datasets.Custom`, which provides functionalities for loading a NumPy dataset consisting of atom types and coordinates, as well as energies, forces or both as the labels.

To add a new dataset, you need to:

1. Write a new class inheriting from :py:mod:`torch_geometric.data.Dataset`, see `here <https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_dataset.html>`_ for a tutorial on that. You may also start from :ref:`one of the base datasets we provide <base datasets>`.
2. Add the new class to the :py:mod:`tensornet.datasets` module (by listing it in the `__all__` variable in the `datasets/__init__.py` file) so that the :ref:`configuration file <configuration-file>` recognizes it.

.. note::

   The dataset must return torch-geometric `Data` objects, containing at least the keys `z` (atom types) and `pos` (atomic coordinates), as well as `y` (label), `neg_dy` (negative derivative of the label w.r.t atom coordinates) or both.


Large datasets: memory-mapped storage
-------------------------------------

Most built-in datasets (ANI, SPICE, COMP6, MACEOFF, QM9q, Ace, GenentechTorsions) derive from :py:class:`tensornet.datasets.memdataset.MemmappedDataset`. It converts the raw data once into flat binary files and then reads each sample from disk on demand with ``numpy.memmap``, so the dataset does not need to fit in memory and can be shared by several dataloader workers.

To use it, subclass ``MemmappedDataset``, set ``self.name``, and implement ``sample_iter``, which yields one ``torch_geometric.data.Data`` object per conformation:

.. code:: python

   import torch
   from torch_geometric.data import Data
   from tensornet.datasets.memdataset import MemmappedDataset


   class MyDataset(MemmappedDataset):
       def __init__(self, root, transform=None, pre_transform=None, pre_filter=None):
           self.name = "MyDataset"  # prefix of the .mmap files in <root>/processed/
           super().__init__(
               root, transform, pre_transform, pre_filter, properties=("y", "neg_dy", "q")
           )

       @property
       def raw_file_names(self):
           return ["my_data.h5"]  # files expected in <root>/raw/

       def download(self):
           ...  # fetch the raw files if they are missing

       def sample_iter(self, mol_ids=False):
           for z, pos, energy, forces, charge in read_my_raw_files(self.raw_paths):
               yield Data(
                   z=torch.tensor(z, dtype=torch.long),
                   pos=torch.tensor(pos, dtype=torch.float32),
                   y=torch.tensor([[energy]]),
                   neg_dy=torch.tensor(forces, dtype=torch.float32),
                   q=torch.tensor(charge),
               )

The first time the dataset is created, ``process()`` calls ``sample_iter`` twice (once to count atoms and conformations, once to write the data) and stores the result in ``<root>/processed/<name>.<property>.mmap``. Later runs reuse these files.

Things to keep in mind:

- ``properties`` can be any subset of ``y`` (energy), ``neg_dy`` (forces), ``q`` (total charge), ``pq`` (partial charges) and ``dp`` (dipole moment), but ``y`` must always be included; loading fails otherwise.
- Storage types are fixed: atomic numbers and total charges are stored as ``int8`` (so they must be at most 127), energies as ``float64``, and positions, forces, partial charges and dipoles as ``float32``.
- The files are named only after ``self.name``. If your dataset has options that change its content (subsets, energy fields, filters), include them in the name, as ``Ace`` and ``MACEOFF`` do with a hash of their arguments. Otherwise a different configuration silently reuses the old files.
- To rebuild the files, delete ``<root>/processed/``.

Smaller datasets can also be loaded fully into memory: the ``Custom`` and ``HDF5`` datasets preload the data when it is smaller than ``--dataset-preload-limit`` (in MB, default 1024).


Datasets and Atomref
--------------------

Compatibility with the :py:mod:`tensornet.priors.Atomref` prior (and thus :ref:`delta learning <delta-learning>`) requires the dataset to define a method called :code:`get_atomref` as follows:

.. code:: python

   class MyDataset(Dataset):
       # ...
       def get_atomref(self, max_z=100):
          """Atomic energy reference values.
	  Args:
	      max_z (int): Maximum atomic number
	  Returns:
	      torch.Tensor: Atomic energy reference values for each element in the dataset.
	  """
          refs = pt.zeros(max_z)
	  # Set the references for each element present in the dataset.
	  refs[1] = -0.500607632585
	  refs[6] = -37.8302333826
	  refs[7] = -54.5680045287
	  refs[8] = -75.0362229210
	  # ...
          return refs.view(-1, 1)




Available Datasets
------------------

.. automodule:: tensornet.datasets
   :noindex:
      
   .. include:: generated/tensornet.datasets.rst
      :start-line: 5

.. _base datasets:

Base Datasets
-------------
The following datasets are used as a base for other datasets.

.. autoclass:: tensornet.datasets.ani.ANIBase
   :noindex:

.. autoclass:: tensornet.datasets.comp6.COMP6Base
   :noindex:

.. autoclass:: tensornet.datasets.memdataset.MemmappedDataset
   :noindex:
