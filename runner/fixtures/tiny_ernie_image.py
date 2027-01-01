"""Tiny ERNIE-Image golden outputs, from diffusers' transformer
(`ErnieImageTransformer2DModel`) and transformers' Ministral 3 (its text
encoder), built small and run once in float32 on the CPU.

No weight is stored: each is a formula of its name (`generated`), which the
Scala tests compute alike (`GeneratedWeights`), and only the outputs are
committed, as text.

  velocity       2 blocks of 2 heads of 128, an MLP of 384, text features of
                 64, 16 latent features: one velocity at σ 0.62 of a 3 × 4
                 image with 7 text tokens, the timestep and its sinusoid in
                 BF16 as the released pipeline holds them
  lora_velocity  the same with a LoRA at 0.8 (diffusers' names and kohya's)
  hidden         Ministral 3 under YaRN (3 layers of 64, 4 query heads over 2
                 of 64): the residual stream after 2 layers, for 20 tokens

Output: runner/test/resources/fixtures/tiny/ernie_image.json

Run from the repository root:
  uv run --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \\
      --with torch --with diffusers --with transformers --with accelerate --with numpy \\
      python runner/fixtures/tiny_ernie_image.py
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from diffusers import ErnieImageTransformer2DModel
from transformers import Ministral3Config, Ministral3ForCausalLM

OUT = Path(__file__).resolve().parent.parent / "test" / "resources" / "fixtures" / "tiny" / "ernie_image.json"
MASK = (1 << 64) - 1


def generated(name, shape):
    """SplitMix64 of FNV-1a(name) + index, its top byte as a multiple of 1/128
    in [−1, 1); a norm's weight is 1 + v / 4, a bias v / 4, a matrix v times
    the power of two nearest 1 / √columns, anything else v: all exact in F32."""
    seed = 0xCBF29CE484222325
    for byte in name.encode():
        seed = ((seed ^ byte) * 0x100000001B3) & MASK
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, math.prod(shape) + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    v = ((z >> np.uint64(56)).astype(np.float64) - 128) / 128
    if name.endswith(".bias"):
        v = v / 4
    elif name.endswith(".weight") and len(shape) == 1:
        v = 1 + v / 4
    elif name.endswith(".weight"):
        v = v * 2.0 ** round(math.log2(1 / math.sqrt(shape[1])))
    return torch.tensor(v, dtype=torch.float32).reshape(shape)


def fill(model):
    state = {name: generated(name, tuple(value.shape)) for name, value in model.state_dict().items()}
    model.load_state_dict(state)
    return state


def bf16(tensor):
    return tensor.to(torch.bfloat16).float()


LORA = [  # the weight, its name in the file, the matrices' names, the alpha (rank 4)
    ("layers.0.self_attention.to_q", "transformer.layers.0.self_attention.to_q", "lora_A", "lora_B", None),
    ("layers.1.self_attention.to_out.0", "transformer.layers.1.self_attention.to_out.0", "lora_A", "lora_B", 2.0),
    ("layers.1.mlp.gate_proj", "lora_unet_layers_1_mlp_gate_proj", "lora_down", "lora_up", 2.0),
    ("text_proj", "transformer.text_proj", "lora_A", "lora_B", None),
    ("adaLN_modulation.1", "transformer.adaLN_modulation.1", "lora_A", "lora_B", None),
]


@torch.no_grad()
def transformer(expected):
    model = ErnieImageTransformer2DModel(
        hidden_size=256, num_attention_heads=2, num_layers=2, ffn_hidden_size=384,
        in_channels=16, out_channels=16, text_in_dim=64).eval()
    state = fill(model)
    sinusoid = model.time_proj.forward
    model.time_proj.forward = lambda t: bf16(sinusoid(t))
    height, width, length = 3, 4, 7
    latents = generated("latents", (height * width, 16)).T.reshape(1, 16, height, width)
    text = generated("text", (1, length, 64))
    timestep = bf16(torch.tensor([0.62], dtype=torch.float32) * 1000)

    def velocity():
        out = model(latents, timestep, text, torch.tensor([length]), return_dict=False)[0]
        return out[0].flatten(1).T

    expected["velocity"] = velocity()
    merged = dict(state)
    for weight, stem, down, up, alpha in LORA:
        w = state[weight + ".weight"]
        a = generated(f"{stem}.{down}.weight", (4, w.shape[1]))
        b = generated(f"{stem}.{up}.weight", (w.shape[0], 4))
        merged[weight + ".weight"] = w + 0.8 * (1 if alpha is None else alpha / 4) * (b @ a)
    model.load_state_dict(merged)
    expected["lora_velocity"] = velocity()


@torch.no_grad()
def text_encoder(expected):
    config = Ministral3Config(
        vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-5, tie_word_embeddings=False,
        max_position_embeddings=1024, sliding_window=None, pad_token_id=None,
        rope_parameters={"rope_type": "yarn", "type": "yarn", "rope_theta": 10000.0, "factor": 16.0,
                         "original_max_position_embeddings": 64, "beta_fast": 32.0, "beta_slow": 1.0,
                         "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1})
    model = Ministral3ForCausalLM(config).eval()
    fill(model)
    ids = torch.arange(20).reshape(1, 20) * 37 % 320
    expected["hidden"] = model(ids, output_hidden_states=True).hidden_states[-2][0]


expected = {}
transformer(expected)
text_encoder(expected)
OUT.write_text("{\n" + ",\n".join(
    f'  "{name}": [{", ".join(f"{v:.7g}" for v in value.flatten().tolist())}]'
    for name, value in expected.items()) + "\n}\n")
for name, value in expected.items():
    print(f"  {name}: {tuple(value.shape)}  |max| {value.abs().max():.4f}")
