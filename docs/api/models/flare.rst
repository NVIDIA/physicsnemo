FLARE and FLARE++
=================

:class:`~physicsnemo.models.flare.FLARE` and
:class:`~physicsnemo.models.flare.FLAREPlusPlus` are transformers for point
clouds and meshes whose token mixers are FLARE or FLARE++ attention. FLARE uses
learned latent queries to gather token information and scatter it back through
a low-rank attention mechanism; FLARE++ synthesizes its routing queries from
each block's current input. See the `FLARE paper
<https://arxiv.org/abs/2508.12594>`__ and the `FLARE++ paper
<https://arxiv.org/abs/2608.11519>`__.

Both models take keyword-only ``v2`` (default ``False``), which selects the
architecture (the example recipe configs set ``v2: true``):

- ``v2=False`` (default, deprecated): the Transolver-based architecture, a
  Transolver whose physics-attention blocks are replaced with ``v2=False``
  FLARE or FLARE++ attention blocks. It supports structured and unstructured
  data, unified position embeddings and time inputs, and keeps the original
  defaults ``n_hidden=256`` and ``slice_num=32``.
- ``v2=True``: a standalone pre-norm transformer (defaults ``n_hidden=128`` and
  ``slice_num=128``). Each block applies a token mixer and an MLP as residual
  branches:

  .. code-block:: text

      x = Mlp(cat(embedding, fx))      # C_in -> 2C -> C
      x = x + Mixer(Norm(x))           # FLARE / FLARE++ attention (v2=True)
      x = x + Mlp(Norm(x))             # C -> mlp_ratio * C -> C
      y = Linear(Norm(x))              # C -> C_out

  The mixer is :class:`~physicsnemo.nn.FLARE` (learned latent queries, with
  per-head QK-norm by default) or :class:`~physicsnemo.nn.FLAREPlusPlus`.
  Norms are RMSNorm by default (``use_rmsnorm=True``) and LayerNorm otherwise.
  Inputs are flattened to ``(B, N, C)``. ``use_te=True`` runs the linear
  layers, norms (fused ``LayerNormMLP`` / ``LayerNormLinear``) and attention on
  Transformer Engine. With ``use_te=False``, both models accept token-sharded
  :class:`~physicsnemo.domain_parallel.ShardTensor` inputs (domain
  parallelism); the output keeps the token sharding.

Options that apply to one architecture only raise a ``ValueError`` when set to
a non-default value with the other: ``unified_pos``, ``ref``,
``structured_shape``, ``time_input`` and FLARE++'s ``attn_scale`` need
``v2=False``; ``use_rmsnorm``, FLARE's ``qk_norm`` and FLARE++'s ``k_norm``,
``share_k0_v0``, ``q_fixed_norm`` and ``gate_logit_init`` need ``v2=True``.

Checkpoints (``.mdlus``) saved before the ``v2`` option existed load with
``v2=False`` through :meth:`~physicsnemo.core.module.Module.from_checkpoint`,
the architecture they were trained with (they store every constructor
argument). Because ``v2=False`` retains the original defaults
``n_hidden=256`` and ``slice_num=32``, weights saved from default-constructed
pre-``v2`` models also load directly with ``load_state_dict`` under
``v2=False``. With ``v2=True``, ``n_hidden`` and ``slice_num`` default to 128
(head dimension 16 with ``n_head=8``).

The FLARE++ attention mechanism is also available to GeoTransolver through its
``"GALE_FPP"`` backend, which uses the ``v2=False`` layer.

Weight decay
------------

With ``v2=True``, the latent queries and FLARE++ gate logits are trained
without weight decay: ``model.no_weight_decay()`` returns their fully qualified
parameter names (none with ``v2=False``), and the optimizer builders of the
external aerodynamics recipe and the darcy example put these parameters in a
parameter group with ``weight_decay=0``.

Activation Checkpointing
------------------------

All FLARE models support the same block-level activation-checkpointing policy
as Transolver. Set ``activation_checkpointing=True`` to enable checkpointing.
By default every block is checkpointed; set ``checkpointing_ratio`` to a value
in ``[0, 1]`` to checkpoint that fraction of blocks, distributed evenly across
the block stack. Checkpointing is disabled by default.

.. code-block:: python

    model = FLARE(
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        activation_checkpointing=True,
        checkpointing_ratio=0.5,
    )

Checkpointing is active only during gradient-enabled training. The native
backend uses PyTorch's non-reentrant checkpoint implementation, while
``use_te=True`` uses Transformer Engine's checkpoint wrapper. The native
PyTorch checkpoint backend can also be combined with ``torch.compile``.

.. autoclass:: physicsnemo.models.flare.FLARE
    :show-inheritance:
    :members:
    :exclude-members: forward

.. autoclass:: physicsnemo.models.flare.FLAREPlusPlus
    :show-inheritance:
    :members:
    :exclude-members: forward
