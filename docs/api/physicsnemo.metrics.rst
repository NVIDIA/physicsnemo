PhysicsNeMo Metrics
====================

.. automodule:: physicsnemo.metrics
.. currentmodule:: physicsnemo.metrics

Basics
-------

PhysicsNeMo provides several general and domain-specific metrics that you can
use in your custom training and inference workflows. PhysicsNeMo optimizes
these metrics for operations on PyTorch tensors.

General Metrics and Statistical Methods
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following table summarizes the available general-purpose statistical
methods and metrics:

.. list-table:: General Metrics and Statistical Methods
   :widths: 20 80
   :header-rows: 1

   * - Metric
     - Description
   * - `physicsnemo.metrics.general.mse.mse <#physicsnemo.metrics.general.mse.mse>`_
     - Mean squared error (MSE) between two tensors
   * - `physicsnemo.metrics.general.mse.rmse <#physicsnemo.metrics.general.mse.rmse>`_
     - Root mean squared error (RMSE) between two tensors
   * - `physicsnemo.metrics.general.histogram.histogram <#physicsnemo.metrics.general.histogram.histogram>`_
     - Histogram of a set of tensors over the leading dimension
   * - `physicsnemo.metrics.general.histogram.cdf <#physicsnemo.metrics.general.histogram.cdf>`_
     - Cumulative distribution function (CDF) of a set of tensors over the
       leading dimension
   * - `physicsnemo.metrics.general.histogram.normal_cdf <#physicsnemo.metrics.general.histogram.normal_cdf>`_
     - Cumulative density function of a normal variable with given mean and standard deviation
   * - `physicsnemo.metrics.general.histogram.normal_pdf <#physicsnemo.metrics.general.histogram.normal_pdf>`_
     - Probability density function of a normal variable with given mean and standard deviation
   * - `physicsnemo.metrics.general.calibration.find_rank <#physicsnemo.metrics.general.calibration.find_rank>`_
     - Find the rank of the observation with respect to the given counts and bins
   * - `physicsnemo.metrics.general.calibration.rank_probability_score <#physicsnemo.metrics.general.calibration.rank_probability_score>`_
     - Rank probability score for the passed ranks
   * - `physicsnemo.metrics.general.entropy.entropy_from_counts <#physicsnemo.metrics.general.entropy.entropy_from_counts>`_
     - Computes the statistical entropy of a random variable using a histogram
   * - `physicsnemo.metrics.general.entropy.relative_entropy_from_counts <#physicsnemo.metrics.general.entropy.relative_entropy_from_counts>`_
     - Computes the relative statistical entropy, or Kullback-Leibler (KL)
       divergence, between two random variables using their histograms
   * - `physicsnemo.metrics.general.crps.crps <#physicsnemo.metrics.general.crps.crps>`_
     - Local continuous ranked probability score (CRPS) by computing a
       histogram and CDF of the predictions
   * - `physicsnemo.metrics.general.wasserstein.wasserstein_from_cdf <#physicsnemo.metrics.general.wasserstein.wasserstein_from_cdf>`_
     - Wasserstein distance between two discrete CDF functions
   * - `physicsnemo.metrics.general.reduction.WeightedMean <#physicsnemo.metrics.general.reduction.WeightedMean>`_
     - Weighted Mean
   * - `physicsnemo.metrics.general.reduction.WeightedStatistic <#physicsnemo.metrics.general.reduction.WeightedStatistic>`_
     - Weighted Statistic
   * - `physicsnemo.metrics.general.reduction.WeightedVariance <#physicsnemo.metrics.general.reduction.WeightedVariance>`_
     - Weighted Variance

The following examples show how to use these metrics in your workflows.


To compute RMSE metric:

.. code:: python

    >>> import torch
    >>> from physicsnemo.metrics.general.mse import rmse
    >>> pred_tensor = torch.randn(16, 32)
    >>> targ_tensor = torch.randn(16, 32)
    >>> rmse(pred_tensor, targ_tensor)
    tensor(1.4781)


To compute the histogram of samples:

.. code:: python

    >>> import torch
    >>> from physicsnemo.metrics.general import histogram
    >>> x = torch.randn(1_000)
    >>> bins, counts = histogram.histogram(x, bins = 10)
    >>> bins
    tensor([-3.7709, -3.0633, -2.3556, -1.6479, -0.9403, -0.2326,  0.4751,  1.1827,
            1.8904,  2.5980,  3.3057])
    >>> counts
    tensor([  3,   9,  43, 150, 227, 254, 206,  81,  24,   3])
  

To use compute the continuous density function (CDF):

.. code:: python

    >>> bins, cdf = histogram.cdf(x, bins = 10)
    >>> bins
    tensor([-3.7709, -3.0633, -2.3556, -1.6479, -0.9403, -0.2326,  0.4751,  1.1827,
            1.8904,  2.5980,  3.3057])
    >>> cdf
    tensor([0.0030, 0.0120, 0.0550, 0.2050, 0.4320, 0.6860, 0.8920, 0.9730, 0.9970,
            1.0000])

To use the histogram for statistical entropy calculations:

.. code:: python

    >> from physicsnemo.metrics.general import entropy
    >>> entropy.entropy_from_counts(counts, bins)
    tensor(0.4146)

Many of the functions operate over batches. For example, if you have a
collection of two-dimensional data, you can compute the histogram over the
collection:

.. code:: python

    >>> import torch
    >>> from physicsnemo.metrics.general import histogram, entropy
    >>> x = torch.randn((1_000, 3, 3))
    >>> bins, counts = histogram.histogram(x, bins = 10)
    >>> bins.shape, counts.shape
    (torch.Size([11, 3, 3]), torch.Size([10, 3, 3]))
    >>> entropy.entropy_from_counts(counts, bins)
    tensor([[0.5162, 0.4821, 0.3976],
            [0.5099, 0.5309, 0.4519],
            [0.4580, 0.4290, 0.5121]])

There are additional metrics that you can use to compute differences between distributions. The additional metrics include,Ranks, Continuous Rank
Probability Skill, and Wasserstein metric.

To compute the CRPS:

.. code:: python

    >>> from physicsnemo.metrics.general import crps
    >>> x = torch.randn((1_000,1))
    >>> y = torch.randn((1,))
    >>> crps.crps(x, y)
    tensor([0.8023])

To compute ranks:

.. code:: python

    >>> from physicsnemo.metrics.general import histogram, calibration
    >>> x = torch.randn((1_000,1))
    >>> y = torch.randn((1,))
    >>> bins, counts = histogram.histogram(x, bins = 10)
    >>> ranks = calibration.find_rank(bins, counts, y)
    tensor([0.1920])

To compute the Wasserstein distance:

.. code:: python 

    >>> from physicsnemo.metrics.general import wasserstein, histogram
    >>> x = torch.randn((1_000,1))
    >>> y = torch.randn((1_000,1))
    >>> bins, cdf_x = histogram.cdf(x)
    >>> bins, cdf_y = histogram.cdf(y, bins = bins)
    >>> wasserstein(bins, cdf_x, cdf_y)
    >>> wasserstein.wasserstein(bins, cdf_x, cdf_y)
    tensor([0.0459])
  

Weighted Reductions
^^^^^^^^^^^^^^^^^^^
PhysicsNeMo currently offers classes for weighted mean and variance reductions.

.. code:: python

    >>> from physicsnemo.metrics.general import reduction
    >>> x = torch.randn((1_000,))
    >>> weights = torch.cos(torch.linspace(-torch.pi/4, torch.pi/4, 1_000))
    >>> wm = reduction.WeightedMean(weights)
    >>> wm(x, dim = 0)
    tensor(0.0365)
    >>> wv = reduction.WeightedVariance(weights)
    >>> wv(x, dim = 0)
    tensor(1.0148)


Online Statistical Methods
^^^^^^^^^^^^^^^^^^^^^^^^^^
PhysicsNeMo currently offers routines that compute means, variances, and
histograms online or out of memory.

.. code:: python 

  >>> import torch
  >>> from physicsnemo.metrics.general import ensemble_metrics as em
  >>> x = torch.randn((1_000, 2)) # Interpret as 1_000 members of size (2,).
  >>> torch.mean(x, dim = 0) # Compute mean of entire data.
  tensor([-0.0545,  0.0267])
  >>> x0, x1 = x[:500], x[500:] # Split data into two.
  >>> M = em.Mean(input_shape = (2,)) # Must pass shape of data
  >>> M(x0) # Compute mean of initial batch.
  tensor([-0.0722,  0.0414])
  >>> M.update(x1) # Update with second batch.
  tensor([-0.0545,  0.0267])


Tensor-Aware Streaming Moments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For worked examples of streaming predictions, combining Gaussian process
moments, and reducing distributed ``ShardTensor`` inputs, see
`Streaming Statistics for Uncertainty Quantification
<https://docs.nvidia.com/physicsnemo/latest/user-guide/streaming_statistics.html>`_.

``Mean`` and ``Variance`` retain their legacy interfaces. Opt into detached,
layout-aware accumulation with ``mode="tensor"``:

.. code-block:: python

    from physicsnemo.metrics.general.ensemble_metrics import Mean, Variance

    stats = Variance(mode="tensor", correction=0)
    for prediction in predictions:
        stats.update(prediction, dim=None)  # One field/observable per call
    mean = stats.mean
    variance = stats.finalize()

    # A batch of observations along one axis:
    other = Variance(mode="tensor", correction=0)
    other.update(additional_predictions, dim=0)
    stats.combine(other)  # Disjoint observations, same output elements/layout

Ordinary tensors remain local even when ``DistributedManager`` is initialized.
``ShardTensor`` reductions follow the observation axis and mesh placements,
completing pending reductions before nonlinear operations. Unreduced spatial
shards stay sharded. All ranks in a participating mesh must follow the same
update schedule.
A rank with no observations supplies an empty shard of the global batch.

``dim=None`` means one observation, not a reduction over all dimensions. To
compute statistics of an observable, compute that observable for each member
before updating its accumulator. For example, the variance of a spatial mean
is not the spatial mean of pointwise variances.

Accumulation detaches values, promotes ``float16`` and ``bfloat16`` to
``float32``, and retains ``float64`` by default. ``like`` or the first update
determines the accumulation dtype. Later inputs can safely widen to that dtype.
``float64`` inputs into inferred ``float32`` raise an error. An explicit
``dtype`` permits casts to that precision. ``dtype=torch.float64`` explicitly
requests higher precision.

``like=template`` can fix the output shape, device, and layout before the first
update.
Empty reads and insufficient sample counts for the requested correction raise
``ValueError``. Tensor-mode ``update`` returns ``None``. Read results with
``finalize`` (or ``Variance.mean``). The built-in mean and variance rules
compute elementwise, equally weighted moments.

The tensor-mode implementation composes a ``TensorAccumulator`` with a
``MeanRule`` or ``VarianceRule``. A new statistic can reuse the same machinery:

.. code-block:: python

    from physicsnemo.metrics.general.tensor_accumulator import TensorAccumulator
    from physicsnemo.metrics.general.moment_rules import MeanRule

    stats = TensorAccumulator(MeanRule())
    stats.update(predictions, dim=0)
    mean = stats.finalize()

A rule implements three pure operations: ``summarize`` produces sufficient
statistics, ``merge`` combines independent states, and ``result`` reads a result.
``summarize`` transfers ownership of its returned state to the accumulator. It
must not retain references to that state or alias caller inputs. ``merge`` must
leave both input states unchanged. Built-in rules can reuse fresh scratch buffers
without mutating stored state. ``combine`` copies a donor's state when needed to
keep the accumulators independent.

State is a dictionary of floating-point tensors and Python integers. Tensor fields
can have different shapes, but each field retains its own shape and layout.
The supplied ``reduce_sum`` helper completes distributed reductions before the
rule performs nonlinear arithmetic. Its ``SumReduction`` signature accepts
``(values, dim, *, keepdim=False)``.

``StatisticRule`` exposes extensible callable hooks for ``summarize`` and
``result``. Each concrete rule declares its accepted auxiliary inputs and result
options. Unsupported keywords raise ``TypeError``. Two rules are equal only when
their statistical configuration matches. Frozen dataclasses suit the built-in
rules.

The accumulator handles the following concerns:

- Detachment
- Precision
- Layout validation
- Ownership
- Lifecycle

Additional tensor inputs must match the shape and layout of ``values``.
``examples/minimal/uq/weighted_mean.py`` demonstrates an external weighted-mean
rule, including collective validation for invalid weights. Extensibility does not
provide a distributed algorithm for arbitrary statistics. The rule must define a
mathematically valid merge and respect collective participation.

For a Gaussian process (GP) mixture, stream the components as follows:

- Stream the component means through
  ``Variance(correction=0, mode="tensor")``.
- Stream the component variances through ``Mean(mode="tensor")``.

Total predictive variance is the sum of these two results. A single GP already
supplies both moments directly. Arbitrary field observables require joint
samples or cross-point covariance. Pointwise variances cannot recover those
correlations.

Refer to ``examples/minimal/uq`` for runnable examples of the following
compositions:

- Local
- Distributed
- GP
- Dropout
- Observable
- Scoring

This path does not require a ``local()`` factory or metric-owned
``synchronize()``. The default constructor still uses legacy behavior,
including its existing implicit world-group reductions and return conventions.

Climate-Related Metrics
^^^^^^^^^^^^^^^^^^^^^^^

To compute the anomaly correlation coefficient, a metric widely used in weather
and climate sciences:

.. code:: python

    >>> import torch
    >>> import numpy as np
    >>> from physicsnemo.metrics.climate.acc import acc
    >>> channels = 1
    >>> img_shape = (32, 64)
    >>> time_means = np.pi / 2 * np.ones((channels, img_shape[0], img_shape[1]), dtype=np.float32)
    >>> x = np.linspace(-180, 180, img_shape[1], dtype=np.float32)
    >>> y = np.linspace(-90, 90, img_shape[0], dtype=np.float32)
    >>> xv, yv = np.meshgrid(x, y)
    >>> pred_tensor_np = np.cos(2 * np.pi * yv / (180))
    >>> targ_tensor_np = np.cos(np.pi * yv / (180))
    >>> pred_tensor = torch.from_numpy(pred_tensor_np).expand(channels, -1, -1)
    >>> targ_tensor = torch.from_numpy(targ_tensor_np).expand(channels, -1, -1)
    >>> means_tensor = torch.from_numpy(time_means)
    >>> lat = torch.from_numpy(y)
    >>> acc(pred_tensor, targ_tensor, means_tensor, lat)
    tensor([0.9841])


.. autosummary::
   :toctree: generated

General
---------

.. automodule:: physicsnemo.metrics.general.mse
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.histogram
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.entropy
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.calibration
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.crps
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.ensemble_metrics
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.reduction
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.general.wasserstein
    :members:
    :show-inheritance:

Weather and Climate Metrics
---------------------------

.. automodule:: physicsnemo.metrics.climate.acc
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.climate.efi
    :members:
    :show-inheritance:

.. automodule:: physicsnemo.metrics.climate.reduction
    :members:
    :show-inheritance:

CAE Metrics
-----------

.. automodule:: physicsnemo.metrics.cae.surface_forces
    :members:
    :show-inheritance:

.. seealso::
    ``physicsnemo.metrics.cae.cfd.compute_force_coefficients``, the deprecated
    numpy version, which projects the force on one direction.
