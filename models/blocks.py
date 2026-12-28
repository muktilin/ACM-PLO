from collections import OrderedDict

import clip
import torch
import torch.nn as nn


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16 inputs safely."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class CrossResidualAttentionBlock(nn.Module):
    """Cross-modal residual attention block fusing language observations into visual tokens."""

    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_x = LayerNorm(d_model)
        self.ln_y = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.attn_mask is not None:
            self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        return self.attn(x, y, y, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln_x(x), self.ln_y(y))
        x = x + self.mlp(self.ln_2(x))
        return x


class Adapter(nn.Module):
    """Bottleneck residual adapter applied at each progressive step in PLO-LLM."""

    def __init__(self, c_in: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CustomTextEncoder(nn.Module):
    """CLIP text encoder wrapper exposing both pooled EOS features and full token sequences."""

    def __init__(self, clip_model, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.dtype = dtype
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.token_embedding = clip_model.token_embedding

    def tokenize(self, text):
        return torch.cat([clip.tokenize(tok) for tok in text])

    def encode_text(self, text, enable_pos_emb: bool = True):
        token_ids = self.tokenize(text)
        return self.forward(token_ids, None, enable_pos_emb)

    def forward(self, token_ids, token_tensors=None, enable_pos_emb: bool = True):
        text_features = token_tensors if token_tensors is not None else self.token_embedding(token_ids)
        text_features = text_features.type(self.dtype)
        x = (
            text_features + self.positional_embedding.type(self.dtype)
            if enable_pos_emb
            else text_features
        )
        x = x.permute(1, 0, 2)  # NLD -> LND
        text_feature = self.transformer(x)
        x = text_feature.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        pooled = x[torch.arange(x.shape[0]), token_ids.argmax(dim=-1)] @ self.text_projection
        return pooled, text_feature
