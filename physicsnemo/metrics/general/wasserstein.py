# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from physicsnemo.diffusion.metrics.wasserstein import (
    wasserstein_from_normal,  # noqa: F401
)
from physicsnemo.metrics.general import histogram

Tensor = torch.Tensor


def wasserstein_from_samples(x: Tensor, y: Tensor, bins: int = 10):
    """1-Wasserstein distances between two sets of samples, computed using
    the discrete CDF on a common grid spanning both sets of samples.

    Parameters
    ----------
    x : Tensor [S, ...]
        Tensor containing one set of samples. The wasserstein metric will be computed
        over the first dimension of the data.
    y : Tensor[S, ...]
        Tensor containing the second set of samples. The wasserstein metric will be computed
        over the first dimension of the data. The shapes of x and y must be compatible.
    bins : int, Optional.
        Optional number of bins to use in the empirical CDF. Defaults to 10.

    Returns
    -------
    Tensor
        The 1-Wasserstein distance between the samples x and y.
    """
    # Avoid overflowing a narrow sample range and rounding scalar bin
    # edges to a narrower sample dtype during comparisons.
    dtype = torch.promote_types(x.dtype, y.dtype)
    dtype = torch.promote_types(dtype, torch.float32)
    if x.dtype in (torch.int32, torch.int64) or y.dtype in (torch.int32, torch.int64):
        if isinstance(bins, int) and not (
            x.is_floating_point() or y.is_floating_point()
        ):
            # Remove a common offset before rounding to floating point.
            # Shift toward zero so even the full int64 span is safe.
            low, high = histogram._get_mins_maxs(x, y)
            offset = low.clamp_min(0) + high.clamp_max(0)
            x, y = x.to(offset.dtype) - offset, y.to(offset.dtype) - offset
        # Keep integer samples exact when comparing against supplied edges.
        if isinstance(bins, Tensor):
            dtype = torch.promote_types(dtype, bins.dtype)
        x = x.to(dtype) if x.is_floating_point() else x
        y = y.to(dtype) if y.is_floating_point() else y

        def grid(low, high, num):
            return histogram._linspace_eager(low.to(dtype), high.to(dtype), num)
    else:
        x, y = x.to(dtype), y.to(dtype)
        grid = histogram._linspace_eager

    # A second cdf() call can expand the grid without rebinding the first CDF.
    # A scripted multiply-add can also shift a bin edge after CUDA warm-up.
    bin_edges = histogram._get_bin_edges(x, y, bins=bins, grid=grid)
    cdf_x = histogram._count_bins(x, bin_edges, cdf=True) / x.shape[0]
    cdf_y = histogram._count_bins(y, bin_edges, cdf=True) / y.shape[0]
    return wasserstein_from_cdf(bin_edges, cdf_x, cdf_y)


def wasserstein_from_cdf(bin_edges: Tensor, cdf_x: Tensor, cdf_y: Tensor) -> Tensor:
    """1-Wasserstein distance between two discrete CDF functions

    This norm is typically used to compare two different forecast ensembles (for X and
    Y). Creates a map of distance and does not accumulate over lat/lon regions.
    Computes

    .. math::

       W(F_X, F_Y) = int[ |F_X(x) - F_Y(x)| ] dx

    where F_X is the empirical cdf of X and F_Y is the empirical cdf of Y.

    Parameters
    ----------
    bin_edges : Tensor
        Tensor containing bin edges. The leading dimension must represent the N+1 bin
        edges.
    cdf_x : Tensor
        Tensor containing a CDF one, defined over bins. The non-zeroth dimensions of
        bins and cdf must be compatible.
    cdf_y : Tensor
        Tensor containing a CDF two, defined over bins. Must be compatible with cdf_x in
        terms of bins and shape.

    Returns
    -------
    Tensor
        The 1-Wasserstein distance between cdf_x and cdf_y
    """
    return torch.sum(
        torch.abs(cdf_x - cdf_y) * (bin_edges[1, ...] - bin_edges[0, ...]), dim=0
    )
