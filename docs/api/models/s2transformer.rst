S2Transformer (Experimental)
============================

S2Transformer is a spherical transformer for gridded geophysical fields. Its
encoder, processor and decoder are built on the quadrature-aware global and
neighborhood attention of `torch-harmonics <https://github.com/NVIDIA/torch-harmonics>`_
(Bonev et al., `arXiv:2505.11157 <https://arxiv.org/abs/2505.11157>`_), so the
attention accounts for the geometry of the sphere. The input, output and
processor grids may differ in resolution and quadrature type, for example a
Legendre-Gauss input decoded to an equiangular output.

S2Transformer is in ``physicsnemo.experimental.models.s2transformer`` and can
change between releases. It needs the optional ``torch_harmonics>=0.9.3``
dependency, installed with ``pip install nvidia-physicsnemo[s2transformer-extras]``
(this extra requires ``torch>=2.14`` and cannot be combined with the ``cu12``,
``natten-*`` or ``transformer-engine-cu12`` extras).

.. autoclass:: physicsnemo.experimental.models.s2transformer.S2Transformer
    :show-inheritance:
    :members:
    :exclude-members: forward

.. autoclass:: physicsnemo.experimental.models.s2transformer.S2ProcessorConfig

.. autoclass:: physicsnemo.experimental.models.s2transformer.S2ResamplingConfig

.. autoclass:: physicsnemo.experimental.models.s2transformer.S2PosEmbedConfig
