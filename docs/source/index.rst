Welcome to the TensorNet Documentation!
=======================================

TensorNet provides state-of-the-art neural network potentials (NNPs) based on the TensorNet and TensorNet2 architectures, and a mechanism to train them. It is integrated with GPU-accelerated molecular dynamics codes like `ACEMD <https://www.acellera.com/products/molecular-dynamics-software-gpu-acemd/>`_, `OpenMM <https://www.openmm.org>`_, and `TorchMD <https://github.com/torchmd/torchmd>`_, and exposes its NNPs as `PyTorch <https://pytorch.org>`_ modules.

TensorNet is based on `TorchMD-Net <https://github.com/torchmd/torchmd-net>`_.


Cite
====

If you use TensorNet in your research, please cite the following papers:

TensorNet2 and AceFF-2.0
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bibtex

    @misc{farr2026aceff2,
      title={AceFF: A State-of-the-Art Machine Learning Potential for Small Molecules},
      author={Stephen E. Farr and Stefan Doerr and Antonio Mirarchi and Alireza Moradzadeh and Francesc Sabanes Zariquiey and Saee Paliwal and Gianni De Fabritiis},
      year={2026},
      eprint={2601.00581},
      archivePrefix={arXiv},
      primaryClass={physics.chem-ph},
      url={https://arxiv.org/abs/2601.00581},
    }

TensorNet
~~~~~~~~~

.. code-block:: bibtex

    @inproceedings{simeon2023tensornet,
      title={TensorNet: Cartesian Tensor Representations for Efficient Learning of Molecular Potentials},
      author={Guillem Simeon and Gianni De Fabritiis},
      booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
      year={2023},
      url={https://openreview.net/forum?id=BEHlPdBZ2e},
    }

TorchMD-Net 2.0
~~~~~~~~~~~~~~~

.. code-block:: bibtex

    @misc{pelaez2024torchmdnet,
      title={TorchMD-Net 2.0: Fast Neural Network Potentials for Molecular Simulations},
      author={Raul P. Pelaez and Guillem Simeon and Raimondas Galvelis and Antonio Mirarchi and Peter Eastman and Stefan Doerr and Philipp Thölke and Thomas E. Markland and Gianni De Fabritiis},
      year={2024},
      eprint={2402.17660},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2402.17660},
    }

.. toctree::
   :hidden:
      
   installation
   usage
   tensornet-train
   datasets
   models
   priors
   api

..
   Indices and tables
   ==================

   * :ref:`genindex`
   * :ref:`modindex`
   * :ref:`search`
