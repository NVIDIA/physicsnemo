PhysicsNeMo Optim
=================

.. automodule:: physicsnemo.optim
.. currentmodule:: physicsnemo.optim

The PhysicsNeMo Optim module provides optimization utilities for training physics-informed
machine learning models. These utilities are designed to work seamlessly with PyTorch's
optimizer ecosystem while providing additional functionality for complex training scenarios.

CombinedOptimizer
-----------------

The :class:`CombinedOptimizer` allows combining multiple PyTorch optimizers into a unified
interface. This is particularly useful when different parts of a model require different
optimization strategies - for example, using Adam for encoder layers and SGD with momentum
for decoder layers.

.. autoclass:: physicsnemo.optim.CombinedOptimizer
    :members:
    :show-inheritance:
    :special-members: __init__

Muon
----

:class:`Muon` is :class:`torch.optim.Muon` with the Newton-Schulz orthogonalization,
that is batched across parameters of the same shape, and has an optional CUDA-graph step
(``cuda_graph=True``).

.. autoclass:: physicsnemo.optim.Muon
    :members:
    :show-inheritance:

ExponentialMovingAverage
------------------------

The :class:`ExponentialMovingAverage` keeps an exponential moving average of a model's
parameters that is updated after each optimizer step by one foreach lerp without a host sync.
Validation can run on the averages inside :meth:`~ExponentialMovingAverage.swapped`.
When it is passed with the model to :func:`~physicsnemo.utils.checkpoint.save_checkpoint`,
as in ``models=[model, ema]``, the averages are saved as a file of their own and the model's
file keeps the trained weights.

.. autoclass:: physicsnemo.optim.ExponentialMovingAverage
    :members:
    :show-inheritance:
