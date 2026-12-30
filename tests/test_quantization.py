"""
Tests for int8 quantization and optional bfloat16 projections.

Verifies:
1. Quantized model produces valid audio (not silence, not NaN)
2. load_model(quantize=True) applies quantization
3. CLI --quantize flag is accepted
4. Backend detection works
"""

from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from pocket_tts import TTSModel
from pocket_tts.main import cli_app
from pocket_tts.modules.stateful_module import init_states
from pocket_tts.modules.transformer import StreamingTransformerLayer
from pocket_tts.quantization import _get_backend

SHORT_TEXT = "Hello, this is a test."
TEST_VOICE = "alba"

runner = CliRunner()


def test_quantized_model_produces_audio():
    model = TTSModel.load_model(quantize=True)
    voice_state = model.get_state_for_audio_prompt(TEST_VOICE)
    audio = model.generate_audio(voice_state, SHORT_TEXT)
    assert audio is not None
    assert len(audio) > 0
    assert not torch.isnan(audio).any(), "Audio contains NaN values"
    assert not torch.isinf(audio).any(), "Audio contains Inf values"
    assert audio.abs().max() > 0, "Audio is silent"


def test_quantize_flag_applies_quantization():
    model_q = TTSModel.load_model(quantize=True)
    model_b = TTSModel.load_model(quantize=False)
    # Quantized model's Linear layers should have different weight types than baseline
    layer_q = model_q.flow_lm.transformer.layers[0]
    layer_b = model_b.flow_lm.transformer.layers[0]
    assert isinstance(layer_q, StreamingTransformerLayer)
    assert isinstance(layer_b, StreamingTransformerLayer)
    assert layer_b.self_attn.in_proj.weight.dtype == torch.float32
    weight_type_q = type(layer_q.self_attn.in_proj.weight).__name__
    weight_type_b = type(layer_b.self_attn.in_proj.weight).__name__
    assert weight_type_q != weight_type_b, (
        f"Attention weights should differ after quantization, got {weight_type_q} for both"
    )


def test_cli_quantize_flag(tmp_path: Path):
    output_file = tmp_path / "quantized_output.wav"
    result = runner.invoke(
        cli_app,
        ["generate", "--quantize", "--text", SHORT_TEXT, "--output-path", str(output_file), "-q"],
    )
    assert result.exit_code == 0, f"CLI failed: {result.output}"


def test_backend_detection():
    backend = _get_backend()
    assert backend in ("torchao", "torch.ao")


@torch.no_grad()
def test_bf16_weights_keep_float32_activations_and_cache():
    model = TTSModel.load_model(bf16_weights=True)
    transformer = model.flow_lm.transformer
    matrices = [m for m in transformer.modules() if isinstance(m, torch.nn.Linear)]
    assert len(matrices) == 4 * len(transformer.layers)
    assert all(m.weight.dtype == torch.bfloat16 for m in matrices)
    assert all(p.dtype == torch.float32 for p in model.mimi.parameters())
    assert model.flow_lm.out_eos.weight.dtype == torch.float32

    state = init_states(model.flow_lm, batch_size=1, sequence_length=2)
    assert all(s["cache"].dtype == torch.float32 for s in state.values())
    x = torch.randn(1, 2, model.flow_lm.dim)
    output = transformer(x, state)
    assert output.dtype == torch.float32 and output.isfinite().all()
    torch.manual_seed(101)
    audio = model.generate_audio(model.get_state_for_audio_prompt(TEST_VOICE), SHORT_TEXT)
    assert audio.isfinite().all() and audio.abs().max() > 0


def test_bf16_weights_exclude_int8():
    with pytest.raises(ValueError, match="quantize"):
        TTSModel.load_model(bf16_weights=True, quantize=True)
