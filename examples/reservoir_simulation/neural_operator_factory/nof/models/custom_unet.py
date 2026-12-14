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

"""Three-level convolutional U-Net blocks for the Neural Operator Factory."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _CustomUNet(nn.Module):
    """Three strided encoder blocks and a decoder with skip connections."""

    dimension: int

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int = 3,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        for name, value in (
            ("input_channels", input_channels),
            ("output_channels", output_channels),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if type(dropout_rate) not in (int, float) or not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must satisfy 0 <= dropout_rate < 1")

        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate
        conv, norm, transpose = (
            (nn.Conv2d, nn.BatchNorm2d, nn.ConvTranspose2d)
            if self.dimension == 2
            else (nn.Conv3d, nn.BatchNorm3d, nn.ConvTranspose3d)
        )
        padding = kernel_size // 2

        def conv_block(in_channels: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                conv(
                    in_channels,
                    output_channels,
                    kernel_size,
                    stride,
                    padding,
                    bias=False,
                ),
                norm(output_channels),
                nn.LeakyReLU(0.1),
                nn.Dropout(dropout_rate) if dropout_rate else nn.Identity(),
            )

        def deconv_block(in_channels: int) -> nn.Sequential:
            return nn.Sequential(
                transpose(
                    in_channels, output_channels, kernel_size=4, stride=2, padding=1
                ),
                nn.LeakyReLU(0.1),
            )

        self.conv1 = conv_block(input_channels, 2)
        self.conv2 = conv_block(output_channels, 2)
        self.conv2_1 = conv_block(output_channels, 1)
        self.conv3 = conv_block(output_channels, 2)
        self.conv3_1 = conv_block(output_channels, 1)
        self.deconv2 = deconv_block(output_channels)
        self.deconv1 = deconv_block(2 * output_channels)
        self.deconv0 = deconv_block(2 * output_channels)
        self.output_layer = conv(
            input_channels + output_channels,
            output_channels,
            kernel_size,
            padding=padding,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate aligned channel-first inputs and restore their spatial shape."""
        if x.ndim != self.dimension + 2 or x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected a batch with {self.input_channels} channels followed by "
                f"{self.dimension} spatial dimensions, got {tuple(x.shape)}"
            )
        if any(size < 8 or size % 8 for size in x.shape[2:]):
            raise ValueError(
                f"Spatial dimensions must be divisible by 8, got {tuple(x.shape[2:])}"
            )

        level1 = self.conv1(x)
        level2 = self.conv2_1(self.conv2(level1))
        level3 = self.conv3_1(self.conv3(level2))
        decoded2 = self.deconv2(level3)
        decoded1 = self.deconv1(torch.cat((level2, decoded2), dim=1))
        decoded0 = self.deconv0(torch.cat((level1, decoded1), dim=1))
        return self.output_layer(torch.cat((x, decoded0), dim=1))

    def count_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class UNet2D(_CustomUNet):
    """Map a channel-first 2D field to the same grid using three skip connections."""

    dimension = 2


class UNet3D(_CustomUNet):
    """Map a channel-first 3D field or spatiotemporal volume to the same grid."""

    dimension = 3


class RecipeUNetLayer(nn.Module):
    """Apply a width-preserving U-Net and return the original grid extents.

    Pad on the high side for the three stride-two encoder levels. When a
    singleton training batch would give BatchNorm just one bottleneck value,
    extend the last axis by one more stride-eight block.
    """

    def __init__(
        self,
        spatial_dim: int,
        channels: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        if spatial_dim not in (2, 3):
            raise ValueError("custom U-Net requires spatial_dim 2 or 3")
        self.spatial_dim = spatial_dim
        block = UNet2D if spatial_dim == 2 else UNet3D
        self.unet = block(channels, channels, kernel_size, dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Pad the grid for the encoder and crop the decoder back to its input extent."""
        spatial = x.shape[2:]
        if len(spatial) != self.spatial_dim or any(size < 1 for size in spatial):
            raise ValueError(
                f"Expected {self.spatial_dim} positive spatial dimensions, got {spatial}"
            )
        pad_high = tuple(-size % 8 for size in spatial)
        if self.training and x.shape[0] == 1 and max(spatial) <= 8:
            pad_high = (*pad_high[:-1], pad_high[-1] + 8)
        if not any(pad_high):
            return self.unet(x)
        # torch's pad tuple starts at the last spatial axis.
        padding = tuple(p for high in reversed(pad_high) for p in (0, high))
        result = self.unet(F.pad(x, padding))
        return result[(..., *(slice(0, size) for size in spatial))]
