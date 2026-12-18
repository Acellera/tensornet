Installation
============

Install TensorNet from PyPI:

.. code-block:: shell

   pip install acellera-tensornet

Or install it from source:

.. code-block:: shell

   git clone https://github.com/Acellera/tensornet.git
   cd tensornet
   pip install -e .

As TensorNet depends on PyTorch, you may need to point pip to the PyTorch index that matches your CUDA version, as described in the `PyTorch instructions <https://pytorch.org/get-started/locally/>`_. For example, for CUDA 12.6:

.. code-block:: shell

   pip install -e . --extra-index-url https://download.pytorch.org/whl/cu126

Other options are ``cu118``, ``cu128``, ``cu130`` and ``cpu``. Keep in mind that the ``cpu`` versions are orders of magnitude slower than CUDA builds and should only be used for testing.

To use the :ref:`pretrained AceFF models <pretrained-models>`, also install ``huggingface_hub``:

.. code-block:: shell

   pip install huggingface_hub


Development install with uv
---------------------------

For development, we recommend using `uv <https://docs.astral.sh/uv/>`_ to install TensorNet in editable mode.
After installing uv, run the following command from the root of the repository to install TensorNet and its dependencies:

.. code-block:: shell

   uv sync

This installs PyTorch for CUDA 12.6 on Linux and Windows. To use a different CUDA version, change the PyTorch index in the ``[tool.uv.sources]`` and ``[[tool.uv.index]]`` sections of `pyproject.toml <https://github.com/Acellera/tensornet/blob/main/pyproject.toml>`_.


.. _migrating:

Migrating from TorchMD-Net
--------------------------

TensorNet started from `TorchMD-Net <https://github.com/torchmd/torchmd-net>`_. If you are coming from it:

- The package is imported as ``tensornet`` instead of ``torchmdnet`` (for example ``from tensornet.models.model import load_model``).
- The training command is ``tensornet-train`` instead of ``torchmd-train``.
- ``TorchMD_Net`` is now ``TensorNetModel`` and ``TMDNETCalculator`` is now ``TensorNetCalculator``. The old names still work.
- The Equivariant Transformer, Transformer and Graph Network models have been removed. Only ``tensornet`` and ``tensornet2`` are available.
- Configuration files and checkpoints that contain options of the removed models (``aggr``, ``neighbor_embedding``, ``num_heads``, ``attn_activation``, ``distance_influence``, ``vector_cutoff``, ``check_errors``) still load. These options are ignored with a warning.
- The checkpoint format has not changed, so existing TensorNet and TensorNet2 checkpoints load with ``load_model`` as before.
