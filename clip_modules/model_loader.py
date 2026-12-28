import os
import warnings
from typing import Union

import torch
from clip.ada_model import AdaCLIP
from clip.clip import _MODELS, _download, _transform, available_models
from clip.model import CLIP


def load(
    name: str,
    device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu",
    jit: bool = False,
    context_length: int = 77,
    download_root: str = None,
    ada: bool = False,
):
    """Load a CLIP (or AdaCLIP with visual adapters) model."""
    if name in _MODELS:
        model_path = _download(_MODELS[name], download_root or os.path.expanduser("~/.cache/clip"))
    elif os.path.isfile(name):
        model_path = name
    else:
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    try:
        jit_model = torch.jit.load(model_path, map_location=device if jit else "cpu").eval()
        state_dict = None
    except RuntimeError:
        if jit:
            warnings.warn(f"File {model_path} is not a JIT archive. Loading as a state dict instead.")
            jit = False
        state_dict = torch.load(model_path, map_location="cpu")

    if jit:
        return jit_model, _transform(jit_model.input_resolution.item())

    model = build_model(state_dict or jit_model.state_dict(), context_length=context_length, ada=ada).to(device)
    if str(device) == "cpu":
        model.float()
    return model, _transform(model.visual.input_resolution)


def build_model(state_dict: dict, context_length: int = 77, ada: bool = False):
    state_dict = dict(state_dict)
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [k for k in state_dict if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")]
        )
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts = [
            len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}")))
            for b in (1, 2, 3, 4)
        ]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    full_positional_embedding = state_dict["positional_embedding"].clone().float()

    if context_length != 77:
        if context_length > 77:
            warnings.warn(
                f"context_length is set to {context_length} (>77); trailing positional embeddings are zero-initialized."
            )
            zeros = torch.zeros((context_length - 77, embed_dim), dtype=state_dict["positional_embedding"].dtype)
            state_dict["positional_embedding"] = torch.cat((state_dict["positional_embedding"], zeros), dim=0)
        else:
            state_dict["positional_embedding"] = state_dict["positional_embedding"][:context_length, :]

    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(
        set(k.split(".")[2] for k in state_dict if k.startswith("transformer.resblocks"))
    )

    model_cls = AdaCLIP if ada else CLIP
    model = model_cls(
        embed_dim,
        image_resolution,
        vision_layers,
        vision_width,
        vision_patch_size,
        context_length,
        vocab_size,
        transformer_width,
        transformer_heads,
        transformer_layers,
    )

    for key in ("input_resolution", "context_length", "vocab_size"):
        state_dict.pop(key, None)

    model.load_state_dict(state_dict, strict=False)
    # Keep full 77-token positional embeddings as a non-parameter attribute for PLO-LLM (context_length=30).
    model.full_positional_embedding = full_positional_embedding
    return model.eval()
