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

"""Writing many TensorBoard scalars of one step as one event."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from physicsnemo.core.version_check import OptionalImport

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

_summary_pb2 = OptionalImport("tensorboard.compat.proto.summary_pb2")


def write_tensorboard_scalars(
    writer: "SummaryWriter", scalars: Mapping[str, float], global_step: int
) -> None:
    r"""Write a mapping of scalar tags to values to TensorBoard as one event.

    TensorBoard reads the event file back as an ``add_scalar`` call per tag
    would write it: the same tags, in the mapping's order, and per tag the same
    step and float32 value. The difference is one record with one wall time,
    where ``add_scalar`` writes a record per tag. The writer's thread opens,
    appends to and closes the event file for each record, behind a queue of
    ten, so logging many tags per step with ``add_scalar`` can make a training
    loop wait for the file system.

    This is not ``SummaryWriter.add_scalars``, which writes each tag to a run
    of its own, to plot them in one chart.

    Parameters
    ----------
    writer : torch.utils.tensorboard.SummaryWriter
        The open writer to write to.
    scalars : Mapping[str, float]
        The values, keyed by their full tags. Each value is converted with
        ``float``.
    global_step : int
        The global step of every value, as in ``SummaryWriter.add_scalar``.

    Examples
    --------
    >>> import tempfile
    >>> from torch.utils.tensorboard import SummaryWriter
    >>> from physicsnemo.utils.logging import write_tensorboard_scalars
    >>> with tempfile.TemporaryDirectory() as log_dir:
    ...     writer = SummaryWriter(log_dir)
    ...     for step in range(3):
    ...         write_tensorboard_scalars(writer, {"loss": 2.0**-step, "lr": 1e-3}, step)
    ...     writer.close()
    """
    Summary = _summary_pb2.Summary
    summary = Summary(
        value=[Summary.Value(tag=k, simple_value=float(v)) for k, v in scalars.items()]
    )
    writer.file_writer.add_summary(summary, global_step)
