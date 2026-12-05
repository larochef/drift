"""Golden tiny MiniMax-H3-Image cases: the transformer without its audio
layers, over the `[text | reference | picture]` layout, at a step that reads
the base head and its step's offset; and the image VAE, its 2-D ViT decoder in
tiles and its encoder (the video VAE's, over one frame) as the mean and as a
draw. Each built by diffusers 0.43 from a shrunk config with seeded random
weights, written under the names the single-file releases use (ComfyUI's,
sd-cpp's, the GGUFs').

    uv run --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \\
        --with torch --with diffusers==0.43.0 --with transformers==5.17.0 --with safetensors \\
        python runner/fixtures/tiny_minimax_h3_image.py [case ...]

Outputs are committed under runner/test/resources/fixtures/tiny/minimax_h3_image*.
"""

import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_diffusion import minimax_h3_original, out, swap_halves  # noqa: E402
from tiny_minimax_h3 import video_encoder_original_name  # noqa: E402

PDD_SIGMAS = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]


def randomized(model, scale_parameters=False):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if re.search(r"norm\d?\.weight$|norm_out\.weight$|_norm\.weight$", name) or (
                "norm" in name and name.endswith("weight") and parameter.dim() == 1
            ):
                parameter.copy_(1 + 0.2 * torch.randn_like(parameter))
            elif scale_parameters and re.search(r"scale\d$", name):
                parameter.copy_(0.5 + 0.2 * torch.randn_like(parameter))
            else:
                fan_in = parameter[0].numel() if parameter.dim() > 1 else 16
                parameter.copy_(torch.randn_like(parameter) / fan_in ** 0.5)
    return model


def transformer():
    """The transformer: two blocks and one text-refiner block of 2 heads of 64
    over 64, 8 latent channels, six output heads. 6 text tokens (the middle 2 a
    vision block, modulated as image), one 4 × 6 reference held at 0.999, a
    4 × 8 picture at step 3 (σ 0.75). Written with the heads fused as the
    single-file releases fuse them: head 0, then each other head minus head
    0."""
    from diffusers import MiniMaxH3ImageTransformer2DModel
    from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence
    torch.manual_seed(31)
    model = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=2, attention_head_dim=64, hidden_size=64, num_layers=2, num_refiner_layers=1,
        ffn_dim=128, in_channels=8, patch_size=(1, 2, 2), text_dim=32, freq_dim=32,
        time_embed_hidden_dim=64, time_embed_dim=32, rope_freq_dim=8, rope_theta=10000.0, num_pdd_heads=6,
    ).eval().float()
    randomized(model)
    text_tokens, reference_h, reference_w, latent_h, latent_w = 6, 4, 6, 4, 8
    tags = torch.ones(text_tokens, dtype=torch.long)
    tags[2:4] = 0
    positions, token_tags, image_indices, text_indices, reference_rows = build_image_packed_sequence(
        tags, [(reference_h, reference_w)], latent_h, latent_w, (1, 2, 2), 0)
    rows = (reference_h // 2) * (reference_w // 2) + (latent_h // 2) * (latent_w // 2)
    image_rows = torch.randn(1, rows, 32)
    text = torch.randn(1, text_tokens, 32)
    step = 3
    time = 1.0 - PDD_SIGMAS[step]
    row_timesteps = torch.full((positions.shape[0],), time)
    row_timesteps[image_indices[:reference_rows]] = 0.999
    timesteps, timestep_indices = torch.unique(row_timesteps, sorted=True, return_inverse=True)
    with torch.no_grad():
        velocity = model(image_rows, text, timesteps, timestep_indices, token_tags, positions.float(),
                         image_indices, text_indices, pdd_step_index=step, return_dict=False)[0][0]
    tensors = minimax_h3_original(model)
    heads = [name for name in tensors if name.startswith("pdd_proj_out.")]
    for kind in ("weight", "bias"):
        parts = [tensors[f"pdd_proj_out.{i}.{kind}"] for i in range(6)]
        tensors[f"final_layer.video_out.{kind}"] = torch.cat([parts[0]] + [part - parts[0] for part in parts[1:]])
    for name in heads:
        del tensors[name]
    folder = out / "minimax_h3_image"
    folder.mkdir(parents=True, exist_ok=True)
    save_file({n: v.contiguous() for n, v in tensors.items()}, folder / "model.safetensors")
    save_file({"reference_rows": image_rows[0, :reference_rows].contiguous(),
               "picture_rows": image_rows[0, reference_rows:].contiguous(),
               "text": text[0].contiguous(), "tags": tags.to(torch.int32),
               "positions": positions.float().contiguous(),
               "velocity": velocity[reference_rows:].float().contiguous(),
               "sigmas": torch.tensor([PDD_SIGMAS[step], PDD_SIGMAS[step + 1]]),
               "shape": torch.tensor([text_tokens, reference_h, reference_w, latent_h, latent_w], dtype=torch.int32)},
              folder / "expected.safetensors")
    print(f"minimax_h3_image: {len(tensors)} tensors, velocity {tuple(velocity.shape)} |max| {velocity.abs().max():.3f}")
    print("  names:", sorted({re.sub(r"\.\d+\.", ".N.", n) for n in tensors}))


def vae():
    """The image VAE: the video VAE's encoder at 32 then 64 channels a level,
    groups of 8; the 2-D ViT decoder of 2 blocks of 2 heads of 64; 8 latent
    channels; 64-pixel tiles overlapping by 16 both ways. A 96 × 112 picture
    encoded (the mean, and a posterior draw off a generator of seed 7 rounded
    to F16, as an edit's reference) and 6 × 7 latents decoded (four tiles,
    blended). Pixels in [−1, 1] in, [0, 1] out; latents normalized."""
    from diffusers import AutoencoderKLMiniMaxH3Image
    torch.manual_seed(41)
    model = AutoencoderKLMiniMaxH3Image(
        latent_channels=8, block_out_channels=(32, 32, 64, 64, 64, 64), norm_num_groups=8, decoder_num_layers=2,
        decoder_num_attention_heads=2, decoder_attention_head_dim=64, decoder_num_register_tokens=4,
        latents_mean=tuple(0.1 * i for i in range(8)), latents_std=tuple(0.5 + 0.1 * i for i in range(8)),
    ).eval().float()
    model.enable_tiling(64, 64, 16, 16)
    randomized(model, scale_parameters=True)
    mean = torch.tensor(model.config.latents_mean).view(1, -1, 1, 1)
    std = torch.tensor(model.config.latents_std).view(1, -1, 1, 1)
    pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    picture = torch.rand(1, 3, 96, 112) * 2 - 1
    with torch.no_grad():
        posterior = model.encode(((picture + 1) / 2 - pixel_mean) / pixel_std, return_dict=False)[0]
        drawn = posterior.sample(generator=torch.Generator().manual_seed(7)).to(torch.float16).float()
        latents = torch.randn(1, 8, 6, 7)
        decoded = model.decode(latents * std + mean, return_dict=False)[0].float()
    decoded = (decoded * pixel_std + pixel_mean).clamp(0, 1)
    state = {name: value.detach().float() for name, value in model.state_dict().items()}
    heads, head = 2, 64
    tensors = {}
    for name, value in state.items():
        if name.startswith("encoder.") or name.startswith("quant_conv."):
            tensors[video_encoder_original_name(name)] = value
            continue
        if re.search(r"\.attn\.to_[kv]\.", name):
            continue
        if ".attn.to_q." in name:
            prefix, kind = name[: name.index(".attn.to_q.")], name.rsplit(".", 1)[1]
            parts = [state[f"{prefix}.attn.to_{p}.{kind}"] for p in "qkv"]
            per_head = [part.reshape(heads, head, *part.shape[1:]) for part in parts]
            tensors[f"{prefix}.attn.to_qkv.{kind}"] = torch.cat(per_head, dim=1).reshape(3 * heads * head, *parts[0].shape[1:])
            continue
        name = name.replace("decoder.proj_in.", "decoder.x_embedder.").replace(".attn.to_out.0.", ".attn.to_out.")
        if ".ff.net.0.proj." in name:
            tensors[name.replace(".ff.net.0.proj.", ".ff.w1.")] = swap_halves(value)
            continue
        tensors[name.replace(".ff.net.2.", ".ff.w2.")] = value
    tensors["latents_mean"] = torch.tensor(model.config.latents_mean)
    tensors["latents_std"] = torch.tensor(model.config.latents_std)
    folder = out / "minimax_h3_image_vae"
    folder.mkdir(parents=True, exist_ok=True)
    save_file({n: v.contiguous() for n, v in tensors.items()}, folder / "model.safetensors")

    def channels_last(z):  # [1, C, h, w] → [h, w, C]
        return z[0].permute(1, 2, 0).contiguous()

    save_file({"picture": channels_last(picture), "mean": channels_last((posterior.mode() - mean) / std),
               "drawn": channels_last((drawn - mean) / std), "latents": channels_last(latents),
               "decoded": channels_last(decoded)}, folder / "expected.safetensors")
    print(f"minimax_h3_image_vae: {len(tensors)} tensors, decoded {tuple(decoded.shape)}")
    print("  names:", sorted({re.sub(r"\.\d+\.", ".N.", n) for n in tensors}))


cases = {"transformer": transformer, "vae": vae}

if __name__ == "__main__":
    for case in sys.argv[1:] or cases:
        cases[case]()
