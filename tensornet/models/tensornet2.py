import torch
from typing import Optional, Tuple
from torch import Tensor, nn
from tensornet.models.utils import MLP
from warnings import warn


import tensornet.models.tensornet as _tn
from tensornet.models.tensornet import (
    _TensorNetBase,
    _decompose_tensor,
    _compose_tensor,
    tensor_norm,
)

# OPT and the warp function bindings are shared with tensornet to ensure consistency.
# tensornet.py performs the try/except detection; we import its results here.
OPT = _tn.OPT
if OPT:
    from tensornet.extensions.warp_ops import (
        fn_compose_tensor as compose_tensor,
        fn_decompose_tensor as decompose_tensor,
        fn_tensor_norm3,
    )
else:
    compose_tensor = _compose_tensor
    decompose_tensor = _decompose_tensor


__all__ = ["TensorNet2"]


class ChargePredict(nn.Module):
    def __init__(self, hidden_channels, activation, q_dim=16, static_shapes=False):
        super(ChargePredict, self).__init__()
        self.q_dim = q_dim
        self.q_norm = nn.LayerNorm(3 * hidden_channels)
        self.q_mlp = MLP(3 * hidden_channels, 2 * q_dim, hidden_channels, activation, 1)
        self.static_shapes = static_shapes
        self.dim_size = 0

        # for torchsript
        self.opt = OPT

    def reset_parameters(self):
        self.q_norm.reset_parameters()
        self.q_mlp.reset_parameters()

    def mol_sum(self, x: Tensor, batch: Tensor) -> Tensor:
        # torch.compile and torch.export don't support .item() calls during tracing
        # The model should be warmed up before compilation to set the correct dim_size
        if torch.compiler.is_compiling():
            pass
        elif torch.jit.is_scripting():
            # TorchScript doesn't support torch.cuda.is_current_stream_capturing()
            # For CPU, always update dim_size (no CUDA graphs on CPU)
            # For CUDA with static_shapes, only update once (first call sets dim_size for CUDA graph capture)
            # For CUDA without static_shapes, always update (dynamic batch sizes)
            if not x.is_cuda or not self.static_shapes or self.dim_size == 0:
                self.dim_size = int(batch.max().item() + 1)
        else:
            is_capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
            if not x.is_cuda or not is_capturing:
                self.dim_size = int(batch.max().item() + 1)
            if is_capturing:
                assert (
                    self.dim_size > 0
                ), "Warming up is needed before capturing the model into a CUDA graph"
                warn(
                    "CUDA graph capture will lock the batch to the current number of samples ({}). Changing this will result in a crash".format(
                        self.dim_size
                    )
                )

        if self.dim_size == 1:
            # do the direct sum
            out = x.sum(dim=0).unsqueeze(0)
        else:
            out = torch.zeros(
                self.dim_size, x.shape[-1], device=x.device, dtype=x.dtype
            )
            out = out.index_add(0, batch, x)

        return out

    def qeq(self, old_charges, f, batch, Q) -> Tensor:

        # if we are using static shapes we can skip the last dummy atom
        if self.static_shapes and not self.opt:
            f = f[:-1]
            old_charges = old_charges[:-1]
            Q = Q[:-1]  # Q is already per atom

        f_u = f**2

        epsilon = 1.0e-6

        F_u = self.mol_sum(f_u, batch)
        F_u = F_u + epsilon
        Q_u = self.mol_sum(old_charges, batch)

        # Q is already per atom
        dQ = Q.unsqueeze(-1) - Q_u[batch]

        F_u = F_u[batch]

        _f = f_u / F_u
        new_charges = old_charges + _f * dQ

        if (
            self.static_shapes and not self.opt
        ):  # add back the dummy atom so shapes match
            new_charges = torch.cat(
                (
                    new_charges,
                    torch.zeros(
                        (1, new_charges.shape[1]),
                        device=new_charges.device,
                        dtype=new_charges.dtype,
                    ),
                )
            )

        return new_charges

    def forward(self, X, batch, Q):
        I, A, S = decompose_tensor(X)
        if not self.opt:
            _x = torch.cat((I, tensor_norm(A), tensor_norm(S)), dim=-1)
        else:
            # for this MLP we directly use the value of I not the norm.
            _AS = compose_tensor(torch.zeros_like(I), A, S)
            _AS_norm = fn_tensor_norm3(_AS)[:, I.shape[-1] :]
            _x = torch.cat((I.squeeze(1), _AS_norm), dim=-1)

        _charges_f = self.q_mlp(self.q_norm(_x))
        charges, _f = _charges_f[:, : self.q_dim], _charges_f[:, self.q_dim :]
        charges = self.qeq(charges, _f, batch, Q)

        return charges


class TensorNet2(_TensorNetBase):
    r"""TensorNet with Neutral Charge Equilibration
    
    
    Combines AIMNet2 style neutral charge equilibration procedure with TensorNet
    
    
    TensorNet: Cartesian Tensor Representations for Efficient Learning of Molecular Potentials; G. Simeon and G. de Fabritiis.
    NeurIPS 2023.

    This function optionally supports periodic boundary conditions with arbitrary triclinic boxes.
    For a given cutoff, :math:`r_c`, the box vectors :math:`\vec{a},\vec{b},\vec{c}` must satisfy certain requirements:

    .. math::

      \begin{align*}
      a_y = a_z = b_z &= 0 \\
      a_x, b_y, c_z &\geq 2 r_c \\
      a_x &\geq 2  b_x \\
      a_x &\geq 2  c_x \\
      b_y &\geq 2  c_y
      \end{align*}

    These requirements correspond to a particular rotation of the system and reduced form of the vectors, as well as the requirement that the cutoff be no larger than half the box width.

    Args:
        hidden_channels (int, optional): Hidden embedding size.
            (default: :obj:`128`)
        q_dim (int, optional): Charge channel size.
            (default: :obj:`16`)
        num_layers (int, optional): The number of interaction layers.
            (default: :obj:`2`)
        num_rbf (int, optional): The number of radial basis functions :math:`\mu`.
            (default: :obj:`32`)
        rbf_type (string, optional): The type of radial basis function to use.
            (default: :obj:`"expnorm"`)
        trainable_rbf (bool, optional): Whether to train RBF parameters with
            backpropagation. (default: :obj:`False`)
        activation (string, optional): The type of activation function to use.
            (default: :obj:`"silu"`)
        cutoff_lower (float, optional): Lower cutoff distance for interatomic interactions.
            (default: :obj:`0.0`)
        cutoff_upper (float, optional): Upper cutoff distance for interatomic interactions.
            (default: :obj:`4.5`)
        max_z (int, optional): Maximum atomic number. Used for initializing embeddings.
            (default: :obj:`128`)
        max_num_neighbors (int, optional): Maximum number of neighbors to return for a
            given node/atom when constructing the molecular graph during forward passes.
            (default: :obj:`64`)
        equivariance_invariance_group (string, optional): Group under whose action on input
            positions internal tensor features will be equivariant and scalar predictions
            will be invariant. O(3) or SO(3).
            (default :obj:`"O(3)"`)
        box_vecs (Tensor, optional):
            The vectors defining the periodic box.  This must have shape `(3, 3)`,
            where `box_vectors[0] = a`, `box_vectors[1] = b`, and `box_vectors[2] = c`.
            If this is omitted, periodic boundary conditions are not applied.
            (default: :obj:`None`)
        static_shapes (bool, optional): Whether to enforce static shapes.
            Makes the model CUDA-graph compatible.
            (default: :obj:`True`)
        output_charges (bool, optional): Whether charges should be output. The current 
            output is done by appending to the node features x that will be passed to the output 
            model. If True the output model must be compatible with the output charges.
            (default: :obj:`False`)
        repulsion (bool, optional): Whether to add the ZBL short-range repulsion term
            (see :py:class:`tensornet.models.utils.RepulsionZBL`) on top of the learned energy.
            (default: :obj:`False`)
    """

    def __init__(
        self,
        hidden_channels=128,
        q_dim=16,
        num_layers=2,
        num_rbf=32,
        rbf_type="expnorm",
        trainable_rbf=False,
        activation="silu",
        cutoff_lower=0,
        cutoff_upper=4.5,
        max_num_neighbors=64,
        max_z=128,
        equivariance_invariance_group="O(3)",
        static_shapes=True,
        dtype=torch.float32,
        box_vecs=None,
        output_charges=False,
        repulsion=False,
    ):
        super().__init__(
            hidden_channels,
            num_layers,
            num_rbf,
            rbf_type,
            trainable_rbf,
            activation,
            cutoff_lower,
            cutoff_upper,
            max_num_neighbors,
            max_z,
            equivariance_invariance_group,
            static_shapes,
            dtype,
            box_vecs,
            q_dim=q_dim,
        )

        self.q_dim = q_dim
        self.output_charges = output_charges

        if not repulsion:
            self.repulsion = None
        else:
            # aceff-omol/TensorNet2 checkpoints trained with repulsion=True include this
            # short-range ZBL term as part of the total energy they were fit against -- see
            # RepulsionZBL's docstring for where its fixed parameters come from.
            from tensornet.models.utils import RepulsionZBL

            self.repulsion = RepulsionZBL(max_z=max_z)
        self.extra_energy: Optional[Tensor] = None

        # one charge prediction after the embedding and one after each interaction layer
        self.charge_predict_0 = ChargePredict(
            hidden_channels, activation, self.q_dim, static_shapes
        )
        self.charge_predicts = nn.ModuleList()
        for _ in range(num_layers):
            self.charge_predicts.append(
                ChargePredict(hidden_channels, activation, self.q_dim, static_shapes)
            )

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.charge_predict_0.reset_parameters()
        for layer in self.charge_predicts:
            layer.reset_parameters()

    def forward(
        self,
        z: Tensor,
        pos: Tensor,
        batch: Tensor,
        box: Optional[Tensor] = None,
        q: Optional[Tensor] = None,
        s: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor, Tensor, Tensor]:
        # Q is the total molecule charge, per atom
        zp, Q, edge_index, edge_weight, edge_vec, edge_attr, graph_info = (
            self._build_graph(z, pos, batch, box, q)
        )

        # in-model short-range repulsion on the main neighbour list (reuses edge_index/edge_weight
        # already computed above); consumed by TensorNetModel.forward() via
        # hasattr(representation_model, "extra_energy"). No-op (None) by default.
        if self.repulsion is not None:
            e_rep = self.repulsion(zp, edge_index, edge_weight)  # [zp.shape[0]]
            self.extra_energy = e_rep[: batch.shape[0]].unsqueeze(
                -1
            )  # real atoms only, [nr, 1]
        else:
            self.extra_energy = None

        X = self.tensor_embedding(zp, graph_info, edge_weight, edge_vec, edge_attr)

        # from the initial embedding we compute some partial charges
        charges = self.charge_predict_0(X, batch, Q)

        # we save them for the ouput layer
        charge_list = [charges]

        for layer, charge_predictor in zip(self.layers, self.charge_predicts):
            # updated node tensor features, with the partial charges as edge features
            X = layer(X, graph_info, edge_weight, edge_attr, None, charges)

            # predict new charges
            charges = charge_predictor(X, batch, Q)
            charge_list.append(charges)

        # append the (num_layers + 1) * q_dim charges for coulomb in the output module
        all_charges: Optional[Tensor] = None
        if self.output_charges:
            all_charges = torch.cat(charge_list, dim=-1)

        return self._output(X, all_charges), None, z, pos, batch
