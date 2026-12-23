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


from typing import Any, Literal

from pydantic import Field, model_validator
from pydantic.dataclasses import dataclass


@dataclass(config={"extra": "forbid"})
class ModelConfig:
    """Model configuration: cfg.model"""

    architecture: Literal["unet", "dit"] = "unet"  # model architecture, "unet" or "dit"
    regression_conditions: list[Literal["background", "invariant"]] = Field(
        default=["background", "invariant"]
    )
    diffusion_conditions: list[Literal["regression", "background", "invariant"]] = (
        Field(default=["regression", "invariant"])
    )
    regression_weights: str | None = (
        None  # file with weights of pre-trained regression model, set to None when training regression or diffusion-only model
    )
    preconditioner: Literal["edm", "time_scaled"] = (
        "edm"  # wrapper of the diffusion network: "edm" (EDM input/output scaling, the network output is x0)
        # or "time_scaled" (times multiplied by time_scale, the network output is training.loss.prediction_type)
    )
    time_scale: float = Field(
        default=999.0, gt=0.0
    )  # factor applied to the times by the "time_scaled" preconditioner
    hyperparameters: dict[str, Any] = Field(
        default={}
    )  # additional parameters to be passed to model


@dataclass(config={"extra": "forbid"})
class PerfConfig:
    """Performance configuration: cfg.training.perf"""

    fp_optimizations: Literal["fp32", "amp-fp16", "amp-bf16"] = (
        "fp32"  # Floating point mode: "fp32", "amp-fp16", "amp-bf16"
    )
    torch_compile: bool = False  # torch.compile training loss forward
    use_apex_gn: bool = (
        False  # Use Apex GroupNorm (enables channels_last memory format)
    )
    allow_tf32: bool = (
        False  # Allow TF32 for matmul and cuDNN (faster but less precise)
    )
    allow_fp16_reduced_precision: bool = (
        False  # Allow reduced precision reductions in fp16
    )


@dataclass(config={"extra": "forbid"})
class MuonConfig:
    """Muon configuration: cfg.training.optimizer.muon (used when name == "muon")"""

    lr: float | None = Field(
        default=None, gt=0
    )  # Muon learning rate, None to use optimizer.lr
    weight_decay: float | None = Field(
        default=None, ge=0.0
    )  # Muon decoupled weight decay, None to use optimizer.weight_decay
    momentum: float = Field(default=0.95, ge=0.0, lt=1.0)  # Momentum factor
    nesterov: bool = True  # Use Nesterov momentum
    ns_steps: int = Field(default=5, ge=1, lt=100)  # Number of Newton-Schulz iterations
    ns_coefficients: tuple[float, float, float] = (
        3.4445,
        -4.775,
        2.0315,
    )  # Newton-Schulz quintic coefficients (a, b, c)
    eps: float = Field(default=1.0e-7, gt=0.0)  # Newton-Schulz normalization floor
    adjust_lr_fn: Literal["original", "match_rms_adamw"] = (
        "match_rms_adamw"  # Shape-dependent LR scaling; "match_rms_adamw" allows sharing the AdamW LR
    )
    include: list[str] = Field(
        default=["blocks."]
    )  # 2-D params whose name contains any of these are optimized by Muon
    exclude: list[str] = Field(
        default=[]
    )  # ... unless their name contains any of these
    min_dim: int = Field(
        default=0, ge=0
    )  # 2-D params whose smaller side is below this are optimized by AdamW
    distributed_ns: bool = True  # Split Newton-Schulz across data-parallel ranks (False: every rank orthogonalizes every matrix)


@dataclass(config={"extra": "forbid"})
class OptimizerConfig:
    """Optimizer configuration: cfg.training.optimizer

    With name "muon", Muon optimizes the 2-D weights selected by ``muon`` and
    AdamW (with the Adam settings below) optimizes all other parameters.
    """

    name: Literal["adam", "adamw", "muon"] | tuple[str, dict[str, Any]] = (
        "adam"  # Optimizer type: "adam", "adamw", "muon"
    )
    lr: float = Field(default=4e-4, gt=0)  # Initial learning rate
    betas: tuple[float, float] = (0.9, 0.999)  # Adam beta parameters
    weight_decay: float = Field(default=0.0, ge=0.0)  # Weight decay (L2 regularization)
    eps: float = Field(default=1.0e-8, gt=0.0)  # Adam epsilon for numerical stability
    fused: bool = True  # Use fused CUDA kernel (faster)
    muon: MuonConfig = Field(default=MuonConfig())  # Muon settings (name == "muon")


@dataclass(config={"extra": "allow"})
class SchedulerConfig:
    """Model configuration: cfg.training.scheduler

    Additional parameters will be passed to the scheduler
    """

    name: str | None = (
        None  # name of scheduler class in torch.optim.lr_scheduler, of None for no scheduling
    )
    lr_rampup_steps: int = Field(
        default=1000, ge=1
    )  # Number of training steps over which to perform linear LR warmup


@dataclass(config={"extra": "forbid"})
class LossConfig:
    """Loss configuration: cfg.training.loss"""

    type: Literal["regression", "edm", "flow_matching"] = (
        "edm"  # "regression", "edm" (denoising score matching), or "flow_matching" (rectified flow)
    )
    prediction_type: Literal["x0", "epsilon", "score", "flow"] = (
        "x0"  # network output: clean state, noise, score, or flow (velocity); must be "x0" with the EDM preconditioner
    )
    # Flow matching parameters (used when type: "flow_matching")
    t_min: float = Field(default=0.0, ge=0.0)  # Lowest flow-matching time (clean data)
    t_max: float = Field(
        default=1.0, le=1.0
    )  # Highest flow-matching time (1 = pure noise)
    # EDM parameters (used when type: "edm")
    sigma_distribution: Literal["lognormal", "loguniform"] = "lognormal"
    sigma_data: float | list[float] = 0.5
    P_mean: float = -1.2  # Center of the lognormal noise distribution
    P_std: float = Field(default=1.2, gt=0.0)  # Std of the lognormal noise distribution
    # Loguniform distribution parameters (used when sigma_distribution: "loguniform")
    sigma_min: float = Field(default=0.002, gt=0.0)  # Minimum noise level
    sigma_max: float = Field(default=80.0, gt=0.0)  # Maximum noise level
    track_sigma_bin_loss: bool = False
    sigma_bin_count: int = Field(default=8, ge=1)
    sigma_bin_edges: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_sigmas(self):
        if self.t_min >= self.t_max:
            raise ValueError("t_min must be smaller than t_max")
        # Converting an epsilon or score prediction to the flow divides by
        # alpha(t) = 1 - t, which is zero at t = 1. Sampling starts at t_max, so
        # this also keeps validation and inference finite.
        if (
            self.type == "flow_matching"
            and self.prediction_type in ("epsilon", "score")
            and self.t_max >= 1.0
        ):
            raise ValueError(
                f"flow_matching with prediction_type '{self.prediction_type}' is "
                "singular at t = 1; set training.loss.t_max below 1 (e.g. 0.99)"
            )
        if self.sigma_min >= self.sigma_max:
            raise ValueError("sigma_min must be smaller than sigma_max")
        sigma_data = (
            self.sigma_data if isinstance(self.sigma_data, list) else [self.sigma_data]
        )
        if any(sigma <= 0 for sigma in sigma_data):
            raise ValueError("sigma_data must be > 0")
        if self.sigma_bin_edges:
            if len(self.sigma_bin_edges) < 2:
                raise ValueError("sigma_bin_edges must contain at least 2 values")
            if any(edge <= 0 for edge in self.sigma_bin_edges):
                raise ValueError("sigma_bin_edges values must be > 0")
            if any(
                self.sigma_bin_edges[i] >= self.sigma_bin_edges[i + 1]
                for i in range(len(self.sigma_bin_edges) - 1)
            ):
                raise ValueError("sigma_bin_edges must be strictly increasing")
        return self


@dataclass(config={"extra": "forbid"})
class TrainingConfig:
    """Training configuration: cfg.training"""

    # General training config items
    rundir: str  # Path where experiement outputs will be saved
    outdir: str = "rundir"  # Root path under which to save training outputs
    experiment_name: str = "stormcast-training"  # Name for the training experiment
    run_id: str = "0"  # Unique ID to use for this training run
    num_data_workers: int = Field(
        default=4, ge=0
    )  # Number of dataloader worker threads per proc
    log_to_wandb: bool = (
        False  # Whether or not to log to Weights & Biases (requires wandb account)
    )
    wandb_mode: Literal["offline", "online"] = (
        "online"  # logging mode, "online" or "offline"
    )
    log_to_tensorboard: bool = (
        False  # Whether to log to TensorBoard (logs saved in rundir/tensorboard)
    )
    seed: int = Field(
        default=-1, ge=-1
    )  # Specify a random seed by setting this to an int > 0
    cudnn_benchmark: bool = True  # Enable/disable CuDNN benchmark mode
    resume_checkpoint: int | Literal["latest"] = (
        "latest"  # epoch number to continue training from, or "latest" for the latest checkpoint
    )
    initial_weights: str | None = (
        None  # if not None, a .mdlus checkpoint to load weights at the start of training; no effect if training continues from a checkpoint
    )
    max_run_steps: int | None = (
        None  # if not None, the maximum number of steps that will be trained on this run (disregarding restarts)
    )

    # Logging frequency
    print_progress_freq: int = Field(
        default=100, ge=1
    )  # How often to print progress, measured in number of training steps
    checkpoint_freq: int = Field(
        default=1000, ge=1
    )  # How often to save the checkpoints, measured in number of training steps
    validation_freq: int = Field(
        default=1000, ge=1
    )  # how often to record the validation loss, measured in number of training steps

    # Optimization hyperparameters
    batch_size: int = Field(
        default=64, ge=1
    )  # Total training batch size -- must be >= (and divisble by) number of GPUs being used
    batch_size_per_gpu: int | Literal["auto"] = (
        "auto"  # Batch size on each GPU, set to an int to force smaller local batch with gradient accumulation
    )
    total_train_steps: int = Field(
        default=16000, ge=1
    )  # Number of total training steps, 16000 with batch size 64 corresponds to StormCast paper regression
    clip_grad_norm: (
        float | Literal[-1]
    ) = -1  # Threshold for gradient clipping, set to -1 to disable

    domain_parallel_size: int = Field(
        default=1, ge=1
    )  # number of domain parallel subdivisions
    force_sharding: bool = (
        False  # use sharded tensors even with a single GPU (mostly useful for testing)
    )

    perf: PerfConfig = Field(default=PerfConfig())
    optimizer: OptimizerConfig = Field(default=OptimizerConfig())
    scheduler: SchedulerConfig = Field(default=SchedulerConfig())

    validation_steps: int = Field(
        default=16, ge=0
    )  # Number of batches to evaluate during validation
    validation_plot_variables: list[str] = Field(
        default=[]
    )  # State channels to plot during validation; empty to disable plotting
    validation_plot_background_channels: list[str] = Field(
        default=[]
    )  # Background channels to show in validation plots (list of names or indices)

    loss: LossConfig = Field(default=LossConfig())

    channel_loss_weights: dict[str, float] | None = (
        None  # per-channel loss weights by state channel name; unlisted channels default to 1.0
    )


@dataclass(config={"extra": "allow"})
class LoaderConfig:
    """Dataloader configuration: cfg.dataset.loader

    Selects and tunes the loading strategy the dataset builds in
    ``make_loader``. Fields that a given backend cannot honor are ignored, so
    the same block is valid for either backend.
    """

    backend: Literal["torch", "datapipes"] = (
        "torch"  # "torch": PyTorch DataLoader (fork workers); "datapipes": PhysicsNeMo datapipe (threads + CUDA streams)
    )
    num_workers: int | None = Field(
        default=None, ge=0
    )  # overrides training.num_data_workers when set
    prefetch_factor: int = Field(default=2, ge=1)  # batches kept in flight
    pin_memory: bool = True  # stage host tensors in pinned memory
    use_streams: bool = (
        True  # datapipes only: overlap H2D + device transforms on a side CUDA stream
    )
    shard_by_domain: bool = True  # give each rank a contiguous slice of EVERY domain, so local batches mix domains


@dataclass(config={"extra": "allow"})
class DatasetConfig:
    """Dataset configuration: cfg.dataset

    Additional parameters are passed to the dataset object.
    """

    name: str  # module and class of the dataset in the datasets directory, e.g. data_loader_hrrr_era5.HrrrEra5Dataset
    loader: LoaderConfig = Field(
        default_factory=LoaderConfig
    )  # how batches are produced; not forwarded to the dataset constructor


@dataclass(config={"extra": "allow"})
class SamplerArgsConfig:
    """Sampler args configuration: cfg.sampler.args

    Additional parameters are passed to the sampler.
    """

    num_steps: int = Field(default=18, ge=1)  # number of diffusion steps


@dataclass(config={"extra": "forbid"})
class SamplerConfig:
    """Sampler configuration: cfg.sampler"""

    name: str
    args: SamplerArgsConfig = Field(default=SamplerArgsConfig())


@dataclass(config={"extra": "forbid"})
class MainConfig:
    """Main configuration: cfg"""

    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    sampler: SamplerConfig

    @model_validator(mode="after")
    def _check_preconditioner(self):
        # The EDM preconditioner scales the network output into the clean state
        if (
            self.training.loss.type != "regression"
            and self.model.preconditioner == "edm"
            and self.training.loss.prediction_type != "x0"
        ):
            raise ValueError(
                "model.preconditioner 'edm' predicts x0; set training.loss.prediction_type "
                "to 'x0' or use model.preconditioner 'time_scaled'"
            )
        return self
