FLARE Attention
===============

FLARE (Fast Low-rank Attention Routing Engine) is a low-rank self-attention
mechanism that aggregates token features into learned latent query slots before
routing information back to the tokens. It provides an alternative to
:class:`~physicsnemo.nn.module.physics_attention.PhysicsAttentionBase` and can
use either PyTorch scaled dot-product attention or Transformer Engine by setting
``use_te=True``.

For details of the method, see the `FLARE paper
<https://arxiv.org/abs/2508.12594>`__.

:class:`~physicsnemo.nn.module.flare_attention.FLARE` and
:class:`~physicsnemo.nn.module.flare_attention.FLAREPlusPlus` take ``v2``
(default ``True``):

- ``v2=True``: keys and values come from ``dim x dim`` projections initialized
  to identity plus small noise (``heads * dim_head`` must equal ``dim``), and
  ``qk_norm=True`` (the default) normalizes queries and keys per head (RMSNorm
  by default, LayerNorm with ``use_rmsnorm=False``). ``no_weight_decay()``
  names the latent parameters to train without weight decay. The attention
  passes run through ``torch.nn.functional.scaled_dot_product_attention``
  (which also handles token-sharded
  :class:`~physicsnemo.domain_parallel.ShardTensor` inputs), or, with
  ``use_te=True``, Transformer Engine ``Linear``, norm and
  ``DotProductAttention`` modules.
- ``v2=False``: the previous layers, for weights trained with them. The input
  is projected to ``heads * dim_head`` channels (``dim_head`` defaults to 64)
  and keys and values come from ``dim_head x dim_head`` projections shared by
  all heads.

Options of one variant (``qk_norm``, ``use_rmsnorm`` and FLARE++'s ``k_norm``,
``share_k0_v0``, ``q_fixed_norm``, ``gate_logit_init`` for ``v2=True``;
FLARE++'s ``attn_scale`` for ``v2=False``) raise a ``ValueError`` when set to a
non-default value with the other.

.. autoclass:: physicsnemo.nn.module.flare_attention.FLARE
   :show-inheritance:
   :members:
   :exclude-members: forward

FLARE++
-------

FLARE++ replaces FLARE's fixed learned routing queries with routing queries
synthesized from the current input. It uses one attention pass to create those
queries and the usual FLARE gather/scatter pair to route information, preserving
linear complexity in the number of input tokens for a fixed query count. With
``v2=True``, the dynamic queries are attended from normalized learned seeds and
added through a per-head sigmoid gate to learned fixed queries.

For details, see the `FLARE++ paper
<https://arxiv.org/abs/2608.11519>`__.

.. autoclass:: physicsnemo.nn.module.flare_attention.FLAREPlusPlus
   :show-inheritance:
   :members:
   :exclude-members: forward
