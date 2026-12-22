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

import json
import random
import zipfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from physicsnemo.core.module import Module
from physicsnemo.models.flare import FLARE, FLAREPlusPlus
from physicsnemo.nn import FLARE as FLAREAttention
from physicsnemo.nn import FLAREPlusPlus as FLAREPlusPlusAttention
from physicsnemo.testing.common import (
    check_ort_version,
    validate_amp,
    validate_checkpoint,
    validate_combo_optims,
    validate_cuda_graphs,
    validate_forward_accuracy,
    validate_jit,
    validate_onnx_export,
    validate_onnx_runtime,
)
from physicsnemo.testing.pytest_plugin import requires_module


def _assert_parameter_gradients_close(
    actual: torch.nn.Module,
    expected: torch.nn.Module,
    *,
    atol: float,
    rtol: float,
):
    """Compare gradients for every parameter in two equivalent models."""
    actual_parameters = dict(actual.named_parameters())
    expected_parameters = dict(expected.named_parameters())
    assert actual_parameters.keys() == expected_parameters.keys()
    for name, expected_parameter in expected_parameters.items():
        torch.testing.assert_close(
            actual_parameters[name].grad,
            expected_parameter.grad,
            atol=atol,
            rtol=rtol,
            msg=lambda msg, name=name: f"{name}: {msg}",
        )


def _make_checkpointing_model_pair(
    model_kwargs: dict[str, object], device: str | torch.device = "cpu"
) -> tuple[FLARE, FLARE]:
    """Build equivalent plain and fully checkpointed FLARE models."""
    plain = FLARE(v2=False, **model_kwargs, activation_checkpointing=False).to(device)
    checkpointed = FLARE(v2=False, **model_kwargs, activation_checkpointing=True).to(
        device
    )
    checkpointed.load_state_dict(plain.state_dict())
    plain.train()
    checkpointed.train()
    return plain, checkpointed


def _load_or_create_output_reference(
    file_name: str, output: torch.Tensor
) -> torch.Tensor:
    """Load a local golden output, or create it and require a second run."""
    reference_path = Path(__file__).parent / "data" / file_name
    if not reference_path.exists():
        torch.save({"output": output.detach().cpu()}, reference_path)
        raise IOError(
            f"Golden output {reference_path} was missing and has been created; "
            "commit it and re-run the test."
        )
    reference = torch.load(reference_path, weights_only=True)
    return next(iter(reference.values())).to(output.device)


@pytest.mark.parametrize(
    "config",
    ["default_structured", "custom_irregular"],
    ids=["with_defaults_structured", "with_custom_irregular"],
)
def test_flare_constructor(config):
    """Test FLARE model constructor and attributes."""
    if config == "default_structured":
        model = FLARE(
            v2=False,
            functional_dim=3,
            out_dim=1,
            structured_shape=(64, 64),
            unified_pos=True,
        )
        assert model.n_hidden == 256, "Default n_hidden should be 256"
        assert model.blocks[0].Attn.q_global.shape[2] == 32  # default slice_num
        assert model.time_input is False, "Default time_input should be False"
        assert model.unified_pos is True
        assert model.structured_shape == (64, 64)
        assert model.embedding_dim == 64  # ref * ref = 8 * 8 = 64
        assert len(model.blocks) == 4, "Default n_layers should be 4"
    else:
        model = FLARE(
            v2=False,
            functional_dim=2,
            out_dim=4,
            embedding_dim=3,
            n_layers=8,
            n_hidden=64,
            dropout=0.1,
            n_head=4,
            act="gelu",
            mlp_ratio=2,
            slice_num=16,
            unified_pos=False,
            structured_shape=None,
            time_input=True,
        )
        assert model.n_hidden == 64
        assert model.time_input is True
        assert model.unified_pos is False
        assert model.structured_shape is None
        assert model.embedding_dim == 3
        assert len(model.blocks) == 8

    assert isinstance(model, Module), "FLARE should inherit from physicsnemo.Module"
    assert hasattr(model, "preprocess"), "Model should have preprocess MLP"
    assert hasattr(model, "blocks"), "Model should have transformer blocks"
    assert hasattr(model, "meta"), "Model should have metadata"


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (
            {
                "functional_dim": 3,
                "out_dim": 1,
                "structured_shape": (8, 8),
                "unified_pos": True,
            },
            (4, 256, 8, 32),
        ),
        (
            {
                "functional_dim": 2,
                "out_dim": 3,
                "embedding_dim": 3,
                "n_layers": 3,
                "n_hidden": 24,
                "n_head": 3,
                "slice_num": 5,
                "structured_shape": None,
            },
            (3, 24, 3, 5),
        ),
    ],
    ids=("defaults", "custom"),
)
def test_flare_plus_plus_constructor(kwargs, expected):
    """Standalone FLARE++ exposes default and custom model configuration."""
    model = FLAREPlusPlus(v2=False, **kwargs)
    n_layers, n_hidden, n_head, n_queries = expected

    assert isinstance(model, Module)
    assert model.n_hidden == n_hidden
    assert len(model.blocks) == n_layers
    assert all(isinstance(block.Attn, FLAREPlusPlusAttention) for block in model.blocks)
    assert all(block.Attn.heads == n_head for block in model.blocks)
    assert all(block.Attn.n_global_queries == n_queries for block in model.blocks)


@pytest.mark.parametrize(
    "n_hidden,n_head,slice_num,file_name",
    [
        (16, 4, 4, "flare_plus_plus_small_output.pth"),
        (24, 3, 5, "flare_plus_plus_custom_output.pth"),
    ],
    ids=("small", "custom_heads"),
)
def test_flare_plus_plus_forward_accuracy(
    device, n_hidden, n_head, slice_num, file_name
):
    """Standalone FLARE++ forward passes match committed golden outputs."""
    if torch.__version__ < "2.12":
        pytest.skip(
            "FLARE++ golden outputs require torch >= 2.12 because "
            "trunc_normal_ initialization changed in PyTorch 2.12."
        )
    torch.manual_seed(1234)
    model = FLAREPlusPlus(
        v2=False,
        functional_dim=2,
        out_dim=2,
        embedding_dim=3,
        n_layers=2,
        n_hidden=n_hidden,
        n_head=n_head,
        mlp_ratio=2,
        slice_num=slice_num,
        structured_shape=None,
    ).to(device)
    functional_input = torch.randn(2, 17, 2).to(device)
    embedding = torch.randn(2, 17, 3).to(device)

    with torch.no_grad():
        output = model(functional_input, embedding)
    reference = _load_or_create_output_reference(file_name, output)
    torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-3)


def test_flare_plus_plus_forward_backward(device):
    """Standalone FLARE++ supports end-to-end backpropagation."""
    model = FLAREPlusPlus(
        v2=False,
        functional_dim=2,
        out_dim=1,
        embedding_dim=3,
        n_layers=2,
        n_hidden=16,
        n_head=4,
        mlp_ratio=1,
        slice_num=4,
    ).to(device)
    functional_input = torch.randn(2, 19, 2, device=device, requires_grad=True)
    embedding = torch.randn(2, 19, 3, device=device, requires_grad=True)

    output = model(functional_input, embedding)
    output.square().mean().backward()

    assert output.shape == (2, 19, 1)
    assert functional_input.grad is not None
    assert embedding.grad is not None
    assert torch.isfinite(functional_input.grad).all()
    assert torch.isfinite(embedding.grad).all()


def test_flare_plus_plus_eval_is_rng_free(device):
    """The standalone FLARE++ model is deterministic during evaluation."""
    torch.manual_seed(44)
    model = FLAREPlusPlus(
        v2=False,
        functional_dim=2,
        out_dim=1,
        embedding_dim=3,
        n_layers=2,
        n_hidden=32,
        dropout=0.4,
        n_head=4,
        mlp_ratio=1,
        slice_num=8,
    ).to(device)
    functional_input = torch.randn(2, 19, 2, device=device)
    embedding = torch.randn(2, 19, 3, device=device)

    model.eval()
    model_device = next(model.parameters()).device
    cpu_rng_before = torch.random.get_rng_state().clone()
    cuda_rng_before = (
        torch.cuda.get_rng_state(model_device).clone()
        if model_device.type == "cuda"
        else None
    )
    with torch.no_grad():
        output_1 = model(functional_input, embedding)
        output_2 = model(functional_input, embedding)

    assert torch.equal(output_1, output_2)
    assert torch.equal(torch.random.get_rng_state(), cpu_rng_before)
    if cuda_rng_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(model_device), cuda_rng_before)


def test_flare_plus_plus_checkpoint_roundtrip(device):
    """Standalone FLARE++ saves and restores through PhysicsNeMo checkpoints."""

    def make_model():
        return FLAREPlusPlus(
            v2=False,
            functional_dim=2,
            out_dim=1,
            embedding_dim=3,
            n_layers=2,
            n_hidden=16,
            n_head=4,
            mlp_ratio=1,
            slice_num=4,
        ).to(device)

    functional_input = torch.randn(1, 13, 2, device=device)
    embedding = torch.randn(1, 13, 3, device=device)
    assert validate_checkpoint(
        make_model(),
        make_model(),
        (functional_input, embedding),
    )


def test_flare_plus_plus_reference_checkpoint(device):
    """The committed FLARE++ checkpoint, saved before ``v2`` existed, loads as v2=False.

    The checkpoint (``mdlus_file_version`` 0.1.0, no ``v2`` argument) was
    saved by the previous FLARE++ model, so it cannot be regenerated with
    this code.
    """
    checkpoint = Path(__file__).parent / "data/flare_plus_plus_v1.mdlus"
    with pytest.warns(UserWarning, match="v2=False"):
        model = Module.from_checkpoint(checkpoint).to(device)
    torch.manual_seed(4321)
    functional_input = torch.randn(1, 13, 2).to(device)
    embedding = torch.randn(1, 13, 3).to(device)
    with torch.no_grad():
        output = model(functional_input, embedding)
    reference = _load_or_create_output_reference(
        "flare_plus_plus_checkpoint_output.pth", output
    )

    assert isinstance(model, FLAREPlusPlus)
    assert model.v2 is False
    torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-3)


def test_flare_plus_plus_torch_compile_fullgraph(device):
    """The standalone FLARE++ model supports full-graph compilation."""
    torch._dynamo.config.error_on_recompile = True
    model = FLAREPlusPlus(
        v2=False,
        functional_dim=2,
        out_dim=1,
        embedding_dim=3,
        n_layers=2,
        n_hidden=16,
        n_head=4,
        mlp_ratio=1,
        slice_num=4,
    ).to(device)
    functional_input = torch.randn(1, 13, 2, device=device)
    embedding = torch.randn(1, 13, 3, device=device)
    expected = model(functional_input, embedding)
    backend = "inductor" if str(device).startswith("cuda") else "aot_eager"
    compiled = torch.compile(model, backend=backend, fullgraph=True)

    actual = compiled(functional_input, embedding)
    repeated = compiled(functional_input, embedding)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(repeated, expected)


def test_flare_activation_checkpointing_matches_outputs_and_gradients(device):
    """Checkpointed FLARE blocks preserve outputs and gradients."""
    kwargs = dict(
        functional_dim=2,
        embedding_dim=3,
        out_dim=2,
        n_layers=3,
        n_hidden=16,
        dropout=0.0,
        n_head=4,
        mlp_ratio=2,
        slice_num=4,
        structured_shape=None,
        use_te=False,
    )
    torch.manual_seed(0)
    plain, checkpointed = _make_checkpointing_model_pair(kwargs, device)

    fx_plain = torch.randn(2, 24, 2, device=device, requires_grad=True)
    embedding_plain = torch.randn(2, 24, 3, device=device, requires_grad=True)
    fx_checkpointed = fx_plain.detach().clone().requires_grad_(True)
    embedding_checkpointed = embedding_plain.detach().clone().requires_grad_(True)

    output_plain = plain(fx_plain, embedding=embedding_plain)
    output_checkpointed = checkpointed(
        fx_checkpointed, embedding=embedding_checkpointed
    )
    torch.testing.assert_close(output_checkpointed, output_plain, atol=1e-6, rtol=1e-5)

    output_plain.square().mean().backward()
    output_checkpointed.square().mean().backward()
    torch.testing.assert_close(fx_checkpointed.grad, fx_plain.grad)
    torch.testing.assert_close(embedding_checkpointed.grad, embedding_plain.grad)
    _assert_parameter_gradients_close(checkpointed, plain, atol=1e-6, rtol=1e-5)


def test_flare_activation_checkpointing_torch_compile(device):
    """torch.compile preserves checkpointed FLARE outputs and gradients."""
    kwargs = dict(
        functional_dim=2,
        embedding_dim=3,
        out_dim=2,
        n_layers=2,
        n_hidden=16,
        dropout=0.0,
        n_head=4,
        mlp_ratio=2,
        slice_num=4,
        structured_shape=None,
        use_te=False,
    )
    plain, checkpointed = _make_checkpointing_model_pair(kwargs, device)
    backend = "inductor" if str(device).startswith("cuda") else "aot_eager"
    compiled_plain = torch.compile(plain, backend=backend, fullgraph=True)
    compiled_checkpointed = torch.compile(checkpointed, backend=backend, fullgraph=True)

    fx_plain = torch.randn(2, 24, 2, device=device, requires_grad=True)
    embedding_plain = torch.randn(2, 24, 3, device=device, requires_grad=True)
    fx_checkpointed = fx_plain.detach().clone().requires_grad_(True)
    embedding_checkpointed = embedding_plain.detach().clone().requires_grad_(True)

    output_plain = compiled_plain(fx_plain, embedding=embedding_plain)
    output_plain.square().mean().backward()
    output_checkpointed = compiled_checkpointed(
        fx_checkpointed, embedding=embedding_checkpointed
    )
    output_checkpointed.square().mean().backward()
    torch.testing.assert_close(output_checkpointed, output_plain, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(fx_checkpointed.grad, fx_plain.grad)
    torch.testing.assert_close(embedding_checkpointed.grad, embedding_plain.grad)
    _assert_parameter_gradients_close(checkpointed, plain, atol=1e-6, rtol=1e-5)


@requires_module("transformer_engine>=2.14.0")
def test_flare_te_basic(device):
    """Test the full FLARE model with Transformer Engine enabled."""
    if device == "cpu":
        pytest.skip("Transformer Engine requires CUDA")

    torch.manual_seed(42)
    model = FLARE(
        v2=False,
        functional_dim=2,
        out_dim=1,
        embedding_dim=3,
        n_layers=2,
        n_hidden=64,
        n_head=4,
        mlp_ratio=2,
        slice_num=7,
        use_te=True,
    ).to(device)
    functional_input = torch.randn(2, 19, 2, device=device)
    embedding = torch.randn(2, 19, 3, device=device)

    output = model(functional_input, embedding=embedding)
    assert output.shape == (2, 19, 1)
    assert not torch.isnan(output).any()
    assert model.use_te is True
    assert model.blocks[0].Attn.use_te is True


@requires_module("transformer_engine>=2.14.0")
def test_flare_te_activation_checkpointing(monkeypatch):
    """Checkpointed Transformer Engine FLARE preserves outputs and gradients."""
    if not torch.cuda.is_available():
        pytest.skip("Transformer Engine requires CUDA")

    monkeypatch.setenv("NVTE_BIAS_GELU_NVFUSION", "0")
    kwargs = dict(
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        n_layers=2,
        n_hidden=64,
        dropout=0.0,
        n_head=4,
        mlp_ratio=2,
        slice_num=8,
        structured_shape=None,
        use_te=True,
    )
    torch.manual_seed(0)
    plain, checkpointed = _make_checkpointing_model_pair(kwargs, "cuda")
    fx_plain = torch.randn(2, 128, 2, device="cuda", requires_grad=True)
    embedding_plain = torch.randn(2, 128, 3, device="cuda", requires_grad=True)
    fx_checkpointed = fx_plain.detach().clone().requires_grad_(True)
    embedding_checkpointed = embedding_plain.detach().clone().requires_grad_(True)

    output_plain = plain(fx_plain, embedding=embedding_plain)
    output_plain.square().mean().backward()
    output_checkpointed = checkpointed(
        fx_checkpointed, embedding=embedding_checkpointed
    )
    output_checkpointed.square().mean().backward()

    torch.testing.assert_close(output_checkpointed, output_plain, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        fx_checkpointed.grad, fx_plain.grad, atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        embedding_checkpointed.grad,
        embedding_plain.grad,
        atol=1e-5,
        rtol=1e-4,
    )
    _assert_parameter_gradients_close(checkpointed, plain, atol=1e-5, rtol=1e-4)


def test_flare_2d_forward(device):
    """Test FLARE 2D forward pass"""
    torch.manual_seed(0)
    model = FLARE(
        v2=False,
        structured_shape=(85, 85),
        n_layers=8,
        n_hidden=64,
        dropout=0,
        n_head=4,
        time_input=False,
        act="gelu",
        mlp_ratio=1,
        functional_dim=1,
        out_dim=1,
        slice_num=32,
        ref=1,
        unified_pos=True,
    ).to(device)

    bsize = 4

    fx = torch.randn(bsize, 85 * 85, 1).to(device)
    embedding = torch.randn(bsize, 85, 85).to(device)

    assert validate_forward_accuracy(
        model,
        (
            fx,
            embedding,
        ),
        file_name="models/flare/data/flare_2d_output.pth",
        atol=2e-3,
    )


def test_flare_irregular_forward(device):
    """Test FLARE irregular forward pass"""
    torch.manual_seed(0)
    model = FLARE(
        v2=False,
        structured_shape=None,
        n_layers=8,
        n_hidden=64,
        dropout=0,
        n_head=4,
        time_input=False,
        act="gelu",
        mlp_ratio=1,
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        slice_num=32,
        ref=1,
        unified_pos=False,
    ).to(device)

    bsize = 4

    embedding = torch.randn(bsize, 12345, 3).to(device)
    functional_input = torch.randn(bsize, 12345, 2).to(device)

    assert validate_forward_accuracy(
        model,
        (
            embedding,
            functional_input,
        ),
        file_name="models/flare/data/flare_irregular_output.pth",
        atol=1e-3,
    )


def test_flare_optims(device):
    """Test FLARE optimizations"""

    def setup_model():
        """Set up fresh FLARE model and inputs for each optim test"""

        model = FLARE(
            v2=False,
            structured_shape=None,
            n_layers=8,
            n_hidden=64,
            dropout=0,
            n_head=4,
            time_input=False,
            act="gelu",
            mlp_ratio=1,
            functional_dim=2,
            embedding_dim=3,
            out_dim=1,
            slice_num=32,
            ref=1,
            unified_pos=False,
        ).to(device)

        if device == "cuda:0":
            bsize = 4
            n_points = 12345
        else:
            bsize = 1
            n_points = 123

        embedding = torch.randn(bsize, n_points, 3).to(device)
        functional_input = torch.randn(bsize, n_points, 2).to(device)

        return model, embedding, functional_input

    # Ideally always check graphs first
    model, pos, invar = setup_model()
    assert validate_cuda_graphs(
        model,
        (
            pos,
            invar,
        ),
    )

    # Check JIT
    model, pos, invar = setup_model()
    assert validate_jit(
        model,
        (
            pos,
            invar,
        ),
    )
    # Check AMP
    model, pos, invar = setup_model()
    assert validate_amp(
        model,
        (
            pos,
            invar,
        ),
    )
    # Check Combo
    model, pos, invar = setup_model()
    assert validate_combo_optims(
        model,
        (
            pos,
            invar,
        ),
    )


def test_flare_checkpoint(device):
    """Test FLARE checkpoint save/load"""
    model_1 = FLARE(
        v2=False,
        structured_shape=None,
        n_layers=8,
        n_hidden=64,
        dropout=0,
        n_head=4,
        time_input=False,
        act="gelu",
        mlp_ratio=1,
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        slice_num=32,
        ref=1,
        unified_pos=False,
    ).to(device)

    model_2 = FLARE(
        v2=False,
        structured_shape=None,
        n_layers=8,
        n_hidden=64,
        dropout=0,
        n_head=4,
        time_input=False,
        act="gelu",
        mlp_ratio=1,
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        slice_num=32,
        ref=1,
        unified_pos=False,
    ).to(device)

    bsize = random.randint(1, 2)

    embedding = torch.randn(bsize, 12345, 3).to(device)
    functional_input = torch.randn(bsize, 12345, 2).to(device)

    assert validate_checkpoint(
        model_1,
        model_2,
        (
            functional_input,
            embedding,
        ),
    )


def test_flare_activation_checkpointing_serialization(tmp_path):
    """FLARE checkpoint metadata preserves its checkpointing policy."""
    kwargs = dict(
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        n_layers=4,
        n_hidden=16,
        n_head=4,
        slice_num=4,
        structured_shape=None,
        use_te=False,
    )
    default_model = FLARE(v2=False, **kwargs)
    checkpointed_model = FLARE(
        v2=False, **kwargs, activation_checkpointing=True, checkpointing_ratio=0.5
    )
    checkpointed_model.load_state_dict(default_model.state_dict())
    assert checkpointed_model.state_dict().keys() == default_model.state_dict().keys()

    checkpoint_path = tmp_path / "flare_checkpointed.mdlus"
    checkpointed_model.save(checkpoint_path)
    restored = Module.from_checkpoint(checkpoint_path)
    assert isinstance(restored, FLARE)
    assert restored._activation_checkpointing_ratio == 0.5
    assert restored.state_dict().keys() == default_model.state_dict().keys()


@check_ort_version()
def test_flare_deploy(device):
    """Test FLARE deployment support"""
    model = FLARE(
        v2=False,
        structured_shape=(85, 85),
        n_layers=8,
        n_hidden=64,
        dropout=0,
        n_head=4,
        time_input=False,
        act="gelu",
        mlp_ratio=1,
        functional_dim=1,
        out_dim=1,
        slice_num=32,
        ref=1,
        unified_pos=True,
    ).to(device)

    bsize = 4

    pos = torch.randn(bsize, 85 * 85, 1).to(device)
    invar = torch.randn(bsize, 85, 85).to(device)

    assert validate_onnx_export(
        model,
        (
            pos,
            invar,
        ),
    )
    assert validate_onnx_runtime(
        model,
        (
            pos,
            invar,
        ),
        1e-2,
        1e-2,
    )


# ---------------------------------------------------------------------------
# v2 selection, variant-only options and checkpoint compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v2_selects_architecture(cls):
    """v2=False (default) builds Transolver; v2=True builds the pre-norm backbone."""
    kwargs = dict(functional_dim=2, embedding_dim=3, out_dim=1, n_hidden=16, n_head=4)
    v2_model = cls(**kwargs, v2=True)
    assert v2_model.v2 is True
    assert {k.split(".")[0] for k in v2_model.state_dict()} == {
        "preprocess",
        "blocks",
        "head",
    }
    assert hasattr(v2_model.blocks[0], "mixer")
    assert v2_model.blocks[0].mixer.v2 is True
    # Tanh-approximate GELU by default.
    assert v2_model.preprocess.layers[1].approximate == "tanh"

    v1_model = cls(**kwargs)
    assert v1_model.v2 is False
    assert not hasattr(v1_model, "head")
    assert v1_model.blocks[0].Attn.v2 is False
    assert v1_model.no_weight_decay() == set()
    # Exact GELU by default, as before v2 existed.
    assert v1_model.preprocess.layers[1].approximate == "none"


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (FLARE, {"v2": True, "structured_shape": (8, 8)}),
        (FLARE, {"v2": True, "unified_pos": True}),
        (FLARE, {"v2": True, "ref": 4}),
        (FLARE, {"v2": True, "time_input": True}),
        (FLAREPlusPlus, {"v2": True, "attn_scale": 0.5}),
        (FLARE, {"v2": False, "qk_norm": False}),
        (FLARE, {"v2": False, "qk_norm": True}),
        (FLARE, {"v2": False, "use_rmsnorm": False}),
        (FLARE, {"v2": False, "use_rmsnorm": True}),
        (FLAREPlusPlus, {"v2": False, "k_norm": False}),
        (FLAREPlusPlus, {"v2": False, "k_norm": True}),
        (FLAREPlusPlus, {"v2": False, "share_k0_v0": False}),
        (FLAREPlusPlus, {"v2": False, "share_k0_v0": True}),
        (FLAREPlusPlus, {"v2": False, "q_fixed_norm": False}),
        (FLAREPlusPlus, {"v2": False, "q_fixed_norm": True}),
        (FLAREPlusPlus, {"v2": False, "gate_logit_init": 0.25}),
        (FLAREPlusPlus, {"v2": False, "gate_logit_init": 1.0}),
    ],
)
def test_variant_only_options_rejected(cls, kwargs):
    """Options of one variant raise when set to a non-default value with the other."""
    other = "False" if kwargs.get("v2", False) else "True"
    with pytest.raises(ValueError, match=f"these options only apply with v2={other}"):
        cls(functional_dim=2, embedding_dim=3, out_dim=1, **kwargs)


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_v1_emits_deprecation_warning(cls):
    """models.FLARE / FLAREPlusPlus emit DeprecationWarning only for v2=False."""
    import warnings

    kwargs = dict(functional_dim=2, embedding_dim=3, out_dim=1, n_hidden=16, n_head=4)
    with pytest.warns(DeprecationWarning, match="v2=False"):
        cls(**kwargs, v2=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        cls(**kwargs, v2=True)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_flare_plus_plus_v1_rejects_te():
    with pytest.raises(ValueError, match="does not support Transformer Engine"):
        FLAREPlusPlus(
            functional_dim=2, embedding_dim=3, out_dim=1, v2=False, use_te=True
        )


def test_v2_rejects_time_input():
    model = FLARE(
        functional_dim=2, embedding_dim=3, out_dim=1, n_hidden=16, n_head=4, v2=True
    )
    fx, embedding = torch.randn(1, 5, 2), torch.randn(1, 5, 3)
    with pytest.raises(ValueError, match="time"):
        model(fx, embedding, time=torch.zeros(1))


def _as_pre_v2_checkpoint(path: Path) -> None:
    """Rewrite an .mdlus file as saved before ``v2`` existed (version 0.1.0)."""
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    args = json.loads(files["args.json"])
    del args["__args__"]["v2"]
    files["args.json"] = json.dumps(args).encode()
    metadata = json.loads(files["metadata.json"])
    metadata["mdlus_file_version"] = "0.1.0"
    files["metadata.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)


@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_pre_v2_checkpoint_loads_as_v1(tmp_path, cls):
    """A checkpoint saved before ``v2`` existed (no ``v2`` arg) builds v2=False."""
    torch.manual_seed(0)
    model = cls(
        v2=False,
        functional_dim=2,
        embedding_dim=3,
        out_dim=1,
        n_layers=2,
        n_hidden=16,
        n_head=4,
        slice_num=4,
    ).eval()
    path = tmp_path / "pre_v2.mdlus"
    model.save(path)
    _as_pre_v2_checkpoint(path)

    with pytest.warns(UserWarning, match="v2=False"):
        restored = Module.from_checkpoint(path)
    assert type(restored) is cls
    assert restored.v2 is False
    assert restored.state_dict().keys() == model.state_dict().keys()
    fx, embedding = torch.randn(1, 13, 2), torch.randn(1, 13, 3)
    restored.eval()
    torch.testing.assert_close(restored(fx, embedding), model(fx, embedding))


@pytest.mark.parametrize("v2", [True, False])
@pytest.mark.parametrize("cls", [FLARE, FLAREPlusPlus])
def test_checkpoint_keeps_v2(tmp_path, cls, v2):
    """Checkpoints saved with ``v2`` restore the same variant, without remapping."""
    kwargs = dict(functional_dim=2, embedding_dim=3, out_dim=1, n_hidden=16, n_head=4)
    model = cls(**kwargs, v2=v2)
    path = tmp_path / "model.mdlus"
    model.save(path)
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
    assert metadata["mdlus_file_version"] == cls.__model_checkpoint_version__
    restored = Module.from_checkpoint(path)
    assert type(restored) is cls
    assert restored.v2 is v2
    assert cls._backward_compat_arg_mapper("0.2.0", {"v2": v2}) == {"v2": v2}


# ---------------------------------------------------------------------------
# v2=True models
# ---------------------------------------------------------------------------


_SMALL = dict(
    functional_dim=2,
    embedding_dim=3,
    out_dim=2,
    n_layers=2,
    n_hidden=16,
    n_head=4,
    mlp_ratio=2,
    slice_num=4,
    v2=True,
)

# v2=True models: FLARE with and without QK-norm, and FLARE++.
_MODELS = {
    "flare": (FLARE, {"qk_norm": False}),
    "flare_qk_norm": (FLARE, {"qk_norm": True}),
    "flarepp": (FLAREPlusPlus, {}),
}


def _inputs(device, batch=2, n=24):
    # Draw on CPU and move, so a given seed yields the same values on every
    # device (the golden-output tests compare all devices to one reference).
    return (
        torch.randn(batch, n, 2).to(device),
        torch.randn(batch, n, 3).to(device),
    )


def test_v2_constructor_defaults():
    """v2=True configuration and model structure with default sizes."""
    model = FLARE(functional_dim=3, out_dim=1, v2=True)
    assert isinstance(model, Module)
    assert model.v2 is True
    assert model.n_hidden == 128
    assert len(model.blocks) == 4
    assert model.embedding_dim is None
    block = model.blocks[0]
    assert isinstance(block.mixer, FLAREAttention)
    assert block.mixer.heads == 8 and block.mixer.n_global_queries == 128
    assert block.mixer.dim_head == 16
    assert isinstance(block.mixer.q_norm, nn.RMSNorm)  # qk_norm=True by default
    # PN input projection C_in -> 2C -> C, tanh-GELU, block MLP ratio 4.
    linears = [m for m in model.preprocess.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (3, 256),
        (256, 128),
    ]
    assert model.preprocess.layers[1].approximate == "tanh"
    assert block.mlp.layers[0].out_features == 512
    # Norm + Linear head.
    assert isinstance(model.head[0], nn.RMSNorm)
    assert model.head[1].out_features == 1

    # FLAREPlusPlus also defaults to n_hidden=128 and slice_num=128 with v2=True.
    model_pp = FLAREPlusPlus(functional_dim=3, out_dim=1, v2=True)
    assert model_pp.n_hidden == 128
    assert model_pp.blocks[0].mixer.n_global_queries == 128


@pytest.mark.parametrize("name", list(_MODELS))
@pytest.mark.parametrize("use_rmsnorm", [True, False])
def test_v2_norm_type(name, use_rmsnorm):
    """use_rmsnorm switches every norm, including the mixers' head norms."""
    cls, kwargs = _MODELS[name]
    model = cls(**_SMALL, use_rmsnorm=use_rmsnorm, **kwargs)
    norm_cls = nn.RMSNorm if use_rmsnorm else nn.LayerNorm
    norms = [m for m in model.modules() if isinstance(m, (nn.RMSNorm, nn.LayerNorm))]
    assert all(type(m) is norm_cls for m in norms)
    # 2 per block + head, plus the mixer norms when present.
    assert len(norms) >= 2 * _SMALL["n_layers"] + 1


def test_v2_flare_plus_plus_constructor():
    """FLARE++ passes its mixer options to every block."""
    model = FLAREPlusPlus(
        **_SMALL, k_norm=False, share_k0_v0=False, gate_logit_init=1.0
    )
    for block in model.blocks:
        assert isinstance(block.mixer, FLAREPlusPlusAttention)
        assert isinstance(block.mixer.k_norm, nn.Identity)
        assert block.mixer.v0_proj is not None
        torch.testing.assert_close(block.mixer.gate_logit, torch.ones(4))


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_init(name):
    """Backbone init keeps the mixers' identity-plus-noise projections and latents."""
    cls, kwargs = _MODELS[name]
    torch.manual_seed(0)
    model = cls(**{**_SMALL, "n_hidden": 64, "slice_num": 16}, **kwargs)
    mixer = model.blocks[0].mixer
    eye = torch.eye(64)
    assert (mixer.k_proj.weight - eye).abs().max() < 0.15
    assert (mixer.v_proj.weight - eye).abs().max() < 0.15
    assert 0.015 < mixer.out_proj.weight.std() < 0.025
    latent = mixer.latent_q if cls is FLARE else mixer.latent_q_fixed
    assert 0.01 < latent.std() < 0.03
    assert model.preprocess.layers[0].weight.std() < 0.03


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_no_weight_decay(name):
    """The model collects the mixers' no-weight-decay parameter names."""
    cls, kwargs = _MODELS[name]
    model = cls(**_SMALL, **kwargs)
    names = model.no_weight_decay()
    if cls is FLARE:
        per_block = {"latent_q"}
    else:
        per_block = {"latent_q0", "latent_q_fixed", "gate_logit"}
    assert names == {f"blocks.{i}.mixer.{n}" for i in range(2) for n in per_block}
    assert names <= dict(model.named_parameters()).keys()


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_forward_backward(device, name):
    """End-to-end forward and gradients to inputs and all parameters."""
    cls, kwargs = _MODELS[name]
    torch.manual_seed(0)
    model = cls(**_SMALL, **kwargs).to(device)
    fx, embedding = (t.requires_grad_(True) for t in _inputs(device))
    out = model(fx, embedding=embedding)
    assert out.shape == (2, 24, 2)
    out.square().mean().backward()
    assert torch.isfinite(fx.grad).all() and torch.isfinite(embedding.grad).all()
    for pname, param in model.named_parameters():
        assert param.grad is not None, pname
        assert torch.isfinite(param.grad).all(), pname


def test_v2_forward_without_embedding(device):
    model = FLARE(
        functional_dim=5, out_dim=3, n_layers=1, n_hidden=16, n_head=4, v2=True
    )
    model = model.to(device)
    assert model(torch.randn(1, 7, 5, device=device)).shape == (1, 7, 3)


def test_v2_embedding_validation():
    model = FLARE(**_SMALL)
    fx, embedding = _inputs("cpu")
    with pytest.raises(ValueError, match="3 channels.*got none"):
        model(fx)
    with pytest.raises(ValueError, match="3 channels.*got 2"):
        model(fx, embedding=fx)
    no_emb = FLARE(**{**_SMALL, "embedding_dim": None, "functional_dim": 5})
    with pytest.raises(ValueError, match="0 channels.*got 3"):
        no_emb(torch.randn(1, 7, 5), embedding=torch.randn(1, 7, 3))
    # A zero-width embedding is accepted.
    assert no_emb(torch.randn(1, 7, 5), embedding=torch.randn(1, 7, 0)).shape == (
        1,
        7,
        2,
    )
    with pytest.raises(ValueError, match="divisible"):
        FLARE(functional_dim=2, out_dim=1, n_hidden=30, n_head=4, v2=True)


@pytest.mark.parametrize("name", list(_MODELS))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_v2_autocast(device, name, dtype):
    """Mixed-precision forward/backward stays finite."""
    if device == "cpu" and dtype == torch.float16:
        pytest.skip("float16 autocast is CUDA-only")
    cls, kwargs = _MODELS[name]
    torch.manual_seed(0)
    model = cls(**_SMALL, **kwargs).to(device)
    fx, embedding = _inputs(device)
    with torch.autocast(device_type=torch.device(device).type, dtype=dtype):
        out = model(fx, embedding=embedding)
    assert torch.isfinite(out).all()
    out.float().square().mean().backward()


@pytest.mark.parametrize(
    "name, file_name",
    [
        ("flare", "models/flare/data/flare_v2_output.pth"),
        ("flare_qk_norm", "models/flare/data/flare_v2_qk_norm_output.pth"),
        ("flarepp", "models/flare/data/flare_v2_plus_plus_output.pth"),
    ],
)
def test_v2_forward_accuracy(device, name, file_name):
    """Forward passes match committed golden outputs."""
    cls, kwargs = _MODELS[name]
    torch.manual_seed(1234)
    model = cls(**_SMALL, **kwargs).to(device)
    torch.manual_seed(1)
    fx, embedding = _inputs(device, n=17)
    assert validate_forward_accuracy(model, (fx, embedding), file_name=file_name)


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_checkpoint(device, name):
    """Save/load roundtrip through physicsnemo checkpoints."""
    cls, kwargs = _MODELS[name]
    model_1 = cls(**_SMALL, **kwargs).to(device)
    model_2 = cls(**_SMALL, **kwargs).to(device)
    fx, embedding = _inputs(device, batch=random.randint(1, 2))
    assert validate_checkpoint(model_1, model_2, (fx, embedding))


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_from_checkpoint(tmp_path, name):
    """Module.from_checkpoint restores the class and its constructor options."""
    cls, kwargs = _MODELS[name]
    model = cls(
        **_SMALL,
        use_rmsnorm=False,
        activation_checkpointing=True,
        checkpointing_ratio=0.5,
        **kwargs,
    )
    path = tmp_path / f"{name}.mdlus"
    model.save(path)
    restored = Module.from_checkpoint(path)
    assert type(restored) is cls
    assert restored.v2 is True
    assert restored._activation_checkpointing_ratio == 0.5
    assert isinstance(restored.head[0], nn.LayerNorm)
    fx, embedding = _inputs("cpu")
    model.eval()
    restored.eval()
    torch.testing.assert_close(restored(fx, embedding), model(fx, embedding))


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_activation_checkpointing_matches(device, name):
    """Checkpointed blocks preserve outputs and gradients."""
    cls, kwargs = _MODELS[name]
    torch.manual_seed(0)
    plain = cls(**_SMALL, **kwargs).to(device)
    checkpointed = cls(**_SMALL, activation_checkpointing=True, **kwargs).to(device)
    checkpointed.load_state_dict(plain.state_dict())
    fx, embedding = _inputs(device)
    out_plain = plain(fx, embedding)
    out_checkpointed = checkpointed(fx, embedding)
    torch.testing.assert_close(out_checkpointed, out_plain, atol=1e-6, rtol=1e-5)
    out_plain.square().mean().backward()
    out_checkpointed.square().mean().backward()
    _assert_parameter_gradients_close(checkpointed, plain, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_torch_compile_fullgraph(device, name):
    """The models compile with fullgraph=True and match eager."""
    cls, kwargs = _MODELS[name]
    model = cls(**_SMALL, **kwargs).to(device).eval()
    fx, embedding = _inputs(device)
    expected = model(fx, embedding)
    backend = "inductor" if str(device).startswith("cuda") else "aot_eager"
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    torch.testing.assert_close(compiled(fx, embedding), expected, atol=1e-5, rtol=1e-4)


def _torch_to_te_state_dict(state_dict: dict) -> dict:
    r"""Map a ``use_te=False`` state dict onto the fused TE block MLPs and head."""
    rename = {
        "norm2.weight": "ln_mlp.layer_norm_weight",
        "norm2.bias": "ln_mlp.layer_norm_bias",
        "mlp.layers.0.weight": "ln_mlp.fc1_weight",
        "mlp.layers.0.bias": "ln_mlp.fc1_bias",
        "mlp.layers.2.weight": "ln_mlp.fc2_weight",
        "mlp.layers.2.bias": "ln_mlp.fc2_bias",
    }
    head = {
        "head.0.weight": "head.layer_norm_weight",
        "head.0.bias": "head.layer_norm_bias",
        "head.1.weight": "head.weight",
        "head.1.bias": "head.bias",
    }
    out = {}
    for key, value in state_dict.items():
        new = head.get(key, key)
        for old_suffix, new_suffix in rename.items():
            if key.startswith("blocks.") and key.endswith("." + old_suffix):
                new = key[: -len(old_suffix)] + new_suffix
        out[new] = value
    return out


@pytest.mark.parametrize("name", list(_MODELS))
def test_v2_use_te_requires_transformer_engine(name, monkeypatch):
    """use_te=True fails clearly when Transformer Engine is missing."""
    import physicsnemo.models.flare.flare as flare_module
    import physicsnemo.nn.module.flare_attention as fa

    class _Missing:
        available = False

    monkeypatch.setattr(flare_module, "te", _Missing())
    monkeypatch.setattr(fa, "te", _Missing())
    cls, kwargs = _MODELS[name]
    with pytest.raises(ImportError, match="Transformer Engine"):
        cls(**_SMALL, use_te=True, **kwargs)


@requires_module("transformer_engine>=2.14.0")
@pytest.mark.parametrize("name", list(_MODELS))
@pytest.mark.parametrize("use_rmsnorm", [True, False])
def test_v2_use_te_matches_pytorch(device, name, use_rmsnorm, monkeypatch):
    """use_te=True builds TE layers and matches the PyTorch backend."""
    if device == "cpu":
        pytest.skip("Transformer Engine requires CUDA")
    # Transformer Engine disables the fused bias+GELU path while executing a
    # non-reentrant checkpoint. Construct all comparison models with that
    # path disabled so the checkpoint comparison below tests checkpointing
    # rather than different TE kernels.
    monkeypatch.setenv("NVTE_BIAS_GELU_NVFUSION", "0")
    import transformer_engine.pytorch as te

    cls, kwargs = _MODELS[name]
    small = dict(_SMALL, n_hidden=32)
    torch.manual_seed(0)
    ref = cls(**small, use_rmsnorm=use_rmsnorm, **kwargs).to(device)
    model = cls(**small, use_rmsnorm=use_rmsnorm, use_te=True, **kwargs).to(device)
    assert model.use_te and all(block.mixer.use_te for block in model.blocks)
    assert isinstance(model.blocks[0].ln_mlp, te.LayerNormMLP)
    assert isinstance(model.head, te.LayerNormLinear)
    assert isinstance(model.preprocess.layers[0], te.Linear)

    result = model.load_state_dict(
        _torch_to_te_state_dict(ref.state_dict()), strict=False
    )
    assert not result.unexpected_keys
    assert all(k.endswith("_extra_state") for k in result.missing_keys)

    fx, embedding = _inputs(device)
    out_ref, out_te = ref(fx, embedding), model(fx, embedding)
    torch.testing.assert_close(out_te, out_ref, atol=5e-3, rtol=5e-3)
    out_te.square().mean().backward()
    for pname, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), pname

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(fx, embedding)
    assert torch.isfinite(out).all()

    checkpointed = cls(
        **small,
        use_rmsnorm=use_rmsnorm,
        use_te=True,
        activation_checkpointing=True,
        **kwargs,
    ).to(device)
    checkpointed.load_state_dict(model.state_dict())
    checkpointed.train()
    torch.testing.assert_close(
        checkpointed(fx, embedding), out_te, atol=1e-5, rtol=1e-4
    )


@requires_module("transformer_engine>=2.14.0")
@pytest.mark.parametrize("use_rmsnorm", [True, False])
def test_v2_use_te_fused_module_init(device, use_rmsnorm):
    """Fused TE MLPs and head get trunc_normal(0.02) weights, zero biases, unit norms."""
    if device == "cpu":
        pytest.skip("Transformer Engine requires CUDA")
    torch.manual_seed(0)
    model = FLARE(
        **dict(_SMALL, n_hidden=128, out_dim=64, mlp_ratio=4),
        use_rmsnorm=use_rmsnorm,
        use_te=True,
    ).to(device)
    params = dict(model.named_parameters())
    weights = [n for n in params if n.endswith(("fc1_weight", "fc2_weight"))]
    assert len(weights) == 2 * _SMALL["n_layers"]
    for name in [*weights, "head.weight"]:
        # TE's own default is normal(0, 0.023).
        assert abs(params[name].std().item() - 0.02) < 1e-3, name
    for name, param in params.items():
        if (
            name.endswith(("fc1_bias", "fc2_bias", "layer_norm_bias"))
            or name == "head.bias"
        ):
            assert torch.all(param == 0), name
        if name.endswith("layer_norm_weight"):
            assert torch.all(param == 1), name


def test_v2_use_te_rejects_unsupported_activation():
    """Transformer Engine's fused MLP only supports a few activations."""
    import physicsnemo.models.flare.flare as flare_module

    with pytest.raises(ValueError, match="not supported with use_te=True"):
        flare_module._te_activation("tanh")


def test_v2_optims(device):
    """CUDA graphs, JIT, AMP and combined optimizations."""

    def setup_model():
        model = FLARE(**_SMALL).to(device)
        return model, *_inputs(device)

    for validate in (
        validate_cuda_graphs,
        validate_jit,
        validate_amp,
        validate_combo_optims,
    ):
        model, fx, embedding = setup_model()
        assert validate(model, (fx, embedding))


@check_ort_version()
def test_v2_deploy(device):
    """ONNX export and runtime."""
    model = FLARE(**_SMALL).to(device)
    fx, embedding = _inputs(device)
    assert validate_onnx_export(model, (fx, embedding))
    assert validate_onnx_runtime(model, (fx, embedding), 1e-2, 1e-2)
