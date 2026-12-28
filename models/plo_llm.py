import os

import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from clip_modules.model_loader import load
from models.blocks import Adapter, CrossResidualAttentionBlock, CustomTextEncoder


def _resolve_prompt_file(config, suffix: str = "") -> str:
    """Locate `<dataset>-llm_prompts<suffix>.npy` across prompt_dir, repo assets, or CWD."""
    filename = f"{config.dataset}-llm_prompts{suffix}.npy"
    candidates = []
    if getattr(config, "prompt_dir", None):
        candidates.append(os.path.join(config.prompt_dir, filename))
    candidates.extend(
        [
            os.path.join("assets", "prompts", filename),
            filename,
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Could not find LLM prompt file '{filename}'. Searched: {candidates}. "
        f"Place it under assets/prompts/ or pass --prompt_dir."
    )


def _resolve_or_build_prompt_features(prompt_path: str, llm_prompts, clip_model, device, batch_size: int = 512):
    """Load precomputed CLIP text features for LLM prompts, or extract and cache them on-the-fly."""
    ft_path = prompt_path.replace("-llm_prompts", "-llm_prompts_ft")
    if os.path.isfile(ft_path):
        return np.load(ft_path, allow_pickle=True)

    print(f"[PLO-LLM] Precomputed feature file not found at '{ft_path}'. Extracting CLIP features...")
    pos_embed_30 = clip_model.full_positional_embedding[:30].to(device=device, dtype=clip_model.dtype)
    attn_mask_30 = torch.full((30, 30), float("-inf"), device=device, dtype=clip_model.dtype).triu_(1)

    level_ft_list = []
    with torch.no_grad():
        for level_idx, level_dict in enumerate(llm_prompts):
            keys = list(level_dict.keys())
            texts = [level_dict[k] for k in keys]
            feat_dict = {}
            for start in range(0, len(keys), batch_size):
                batch_keys = keys[start : start + batch_size]
                batch_texts = texts[start : start + batch_size]
                tokens = clip.tokenize(batch_texts, context_length=30, truncate=True).to(device)
                x = clip_model.token_embedding(tokens).type(clip_model.dtype) + pos_embed_30
                x = x.permute(1, 0, 2)
                x = clip_model.transformer.forward_custom_attn_mask(x, attn_mask_30)
                x = x.permute(1, 0, 2)
                x = clip_model.ln_final(x).type(clip_model.dtype)
                pooled = x[torch.arange(x.shape[0], device=device), tokens.argmax(dim=-1)] @ clip_model.text_projection
                pooled_np = pooled.float().cpu().numpy()
                for k, vec in zip(batch_keys, pooled_np):
                    feat_dict[k] = vec[None, :]
            level_ft_list.append(feat_dict)

    try:
        os.makedirs(os.path.dirname(ft_path) or ".", exist_ok=True)
        np.save(ft_path, np.array(level_ft_list, dtype=object))
        print(f"[PLO-LLM] Cached extracted features to '{ft_path}'.")
    except OSError as exc:
        print(f"[PLO-LLM] Warning: could not cache features to '{ft_path}': {exc}")

    return level_ft_list


class LLMSOSPAdapter(nn.Module):
    """PLO-LLM: Progressive Language-based Observations guided by multi-step LLM descriptions."""

    LLM_CONTEXT_LENGTH = 30

    def __init__(self, config, attributes, classes, offset: int, device):
        super().__init__()
        self.config = config
        self.attributes = attributes
        self.classes = classes
        self.offset = offset
        self.device = device
        self.enable_pos_emb = True
        self.dtype = torch.float32
        self.level = config.level

        clip_model, self.preprocess = load(
            config.clip_model,
            device=self.device,
            context_length=config.context_length,
            ada=config.use_adapter,
        )
        self.clip = clip_model.to(self.device)
        self.attr_dropout = nn.Dropout(config.attr_dropout)
        self.token_ids, soft_att_obj, ctx_vectors = self.construct_soft_prompt()

        prompt_suffix = "_open" if getattr(config, "open_world", False) else ""
        prompt_path = _resolve_prompt_file(config, suffix=prompt_suffix)
        all_prompts = np.load(prompt_path, allow_pickle=True)
        all_prompts_ft = _resolve_or_build_prompt_features(prompt_path, all_prompts, self.clip, self.device)
        self.llm_prompts = all_prompts[-self.level :]
        self.llm_prompts_ft = all_prompts_ft[-self.level :]
        self._pair_cache = {}

        self.pos_embedding_cl_30 = clip_model.full_positional_embedding[: self.LLM_CONTEXT_LENGTH].detach().to(
            self.device
        )
        self.attn_mask_30 = self.build_attention_mask(self.LLM_CONTEXT_LENGTH).to(self.device)
        self.text_encoder = CustomTextEncoder(self.clip, self.dtype)

        for p in self.parameters():
            p.requires_grad = False

        self.soft_att_obj = nn.Parameter(soft_att_obj.detach().to(self.device))
        self.soft_prompt = nn.Parameter(ctx_vectors.detach().to(self.device))
        self.weight = config.res_w
        self.txt2img_transform_layer1 = nn.Linear(config.width_txt, config.width_img)
        self.txt2img_transform_layer2 = nn.Linear(self.LLM_CONTEXT_LENGTH, config.patch)
        self.crossblock_img = CrossResidualAttentionBlock(config.width_img, config.width_img // 64)
        self.dropout = nn.Dropout(0.3)
        self.step_adapter = Adapter(config.width_txt, 4).to(clip_model.dtype)
        self.lamda = config.lamda
        self._eval_text_cache = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_text_cache.clear()
        self.clip.eval()
        for param in self.clip.parameters():
            param.requires_grad = False
        if self.config.use_adapter:
            self.clip.train_adapter()
        return self

    def construct_soft_prompt(self):
        token_ids = clip.tokenize("a photo of x x", context_length=self.config.context_length).to(self.device)
        tokenized = torch.cat(
            [clip.tokenize(tok, context_length=self.config.context_length) for tok in self.attributes + self.classes]
        )
        orig_token_embedding = self.clip.token_embedding(tokenized.to(self.device))

        soft_att_obj = torch.zeros(
            (len(self.attributes) + len(self.classes), orig_token_embedding.size(-1)),
            device=self.device,
        )
        for idx, rep in enumerate(orig_token_embedding):
            eos_idx = tokenized[idx].argmax()
            soft_att_obj[idx, :] = torch.mean(rep[1:eos_idx, :], dim=0)

        ctx_init = "a photo of "
        n_ctx = len(ctx_init.split())
        prompt = clip.tokenize(ctx_init, context_length=self.config.context_length).to(self.device)
        with torch.no_grad():
            embedding = self.clip.token_embedding(prompt)
        ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
        return token_ids, soft_att_obj, ctx_vectors

    def construct_token_tensors(self, pair_idx: torch.Tensor) -> torch.Tensor:
        attr_idx, obj_idx = pair_idx[:, 0], pair_idx[:, 1]
        class_token_ids = self.token_ids.repeat(len(pair_idx), 1)
        token_tensor = self.clip.token_embedding(class_token_ids.to(self.device)).type(self.clip.dtype)

        soft_att_obj = self.attr_dropout(self.soft_att_obj)
        eos_idx = int(self.token_ids[0].argmax())
        token_tensor[:, eos_idx - 2, :] = soft_att_obj[attr_idx].type(self.clip.dtype)
        token_tensor[:, eos_idx - 1, :] = soft_att_obj[obj_idx + self.offset].type(self.clip.dtype)
        token_tensor[:, 1 : len(self.soft_prompt) + 1, :] = self.soft_prompt.type(self.clip.dtype)
        return token_tensor

    def visual(self, x: torch.Tensor):
        x = self.clip.visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_token = self.clip.visual.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.clip.visual.positional_embedding.to(x.dtype)
        x = self.clip.visual.ln_pre(x)

        img_feature = self.clip.visual.transformer(x.permute(1, 0, 2))
        pooled = self.imgft_to_logit(img_feature)
        return pooled, img_feature

    def imgft_to_logit(self, img_feature: torch.Tensor) -> torch.Tensor:
        x = img_feature.permute(1, 0, 2)
        x = self.clip.visual.ln_post(x[:, 0, :])
        if self.clip.visual.proj is not None:
            x = x @ self.clip.visual.proj
        return x

    def txt2img(self, x: torch.Tensor) -> torch.Tensor:
        x = self.txt2img_transform_layer1(x)
        x = rearrange(x, "t l c -> c l t")
        x = self.txt2img_transform_layer2(x)
        x = self.dropout(x)
        return x.permute(2, 1, 0)

    @torch.no_grad()
    def _get_level_cache(self, idx: torch.Tensor, level: int):
        cache_key = (idx.shape[0], int(idx[0, 0]), int(idx[0, 1]), int(idx[-1, 0]), int(idx[-1, 1]), level)
        if cache_key not in self._pair_cache:
            llm_dict = self.llm_prompts[level]
            llm_ft_dict = self.llm_prompts_ft[level]
            idx_cpu = idx.detach().cpu().tolist()
            llm_list = []
            feat_list = []
            for a_i, o_i in idx_cpu:
                pair_key = (self.attributes[a_i], self.classes[o_i])
                llm_list.append(llm_dict[pair_key])
                feat = np.asarray(llm_ft_dict[pair_key], dtype=np.float32).reshape(-1)
                feat_list.append(feat)
            text_fts = torch.from_numpy(np.stack(feat_list, axis=0)).to(self.device)
            text_fts_norm = text_fts / text_fts.norm(dim=-1, keepdim=True)
            self._pair_cache[cache_key] = (llm_list, text_fts_norm)
        return self._pair_cache[cache_key]

    @torch.no_grad()
    def gen_txt_ft(self, text_features: torch.Tensor) -> torch.Tensor:
        x = (
            text_features + self.pos_embedding_cl_30.type(self.dtype)
            if self.enable_pos_emb
            else text_features
        )
        x = x.permute(1, 0, 2)
        return self.clip.transformer.forward_custom_attn_mask(x, self.attn_mask_30)

    @staticmethod
    @torch.no_grad()
    def build_attention_mask(context_length: int) -> torch.Tensor:
        mask = torch.empty(context_length, context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def progressive_observe(self, img_ft: torch.Tensor, idx: torch.Tensor, target_pairs=None, ratio: float = 0.2):
        logits_list = []
        scale = self.clip.logit_scale.exp()

        for level in range(self.level):
            llm_list, llm_text_norm = self._get_level_cache(idx, level)
            batch_img = self.imgft_to_logit(img_ft)
            batch_img = ratio * self.step_adapter(batch_img) + (1 - ratio) * batch_img
            batch_img_norm = batch_img / batch_img.norm(dim=-1, keepdim=True)

            logits_llm_img = scale * batch_img_norm @ llm_text_norm.t()
            logits_list.append(logits_llm_img)

            fuse_idxs = target_pairs if (self.training and target_pairs is not None) else torch.argmax(logits_llm_img, dim=-1)
            selected_texts = [llm_list[i] for i in fuse_idxs.detach().cpu().tolist()]
            with torch.no_grad():
                llm_tokens = clip.tokenize(selected_texts, context_length=self.LLM_CONTEXT_LENGTH, truncate=True).to(
                    self.device
                )
                fuse_llm_embs = self.clip.token_embedding(llm_tokens)
                llm_ft = self.gen_txt_ft(fuse_llm_embs)

            llm_t2i = self.txt2img(llm_ft.detach())
            new_img_ft = self.crossblock_img(img_ft, llm_t2i)
            img_ft = self.weight * img_ft + (1 - self.weight) * new_img_ft

        return logits_list

    def _encode_pair_text(self, idx: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        if self.training or len(idx) <= chunk_size:
            token_tensor = self.construct_token_tensors(idx)
            text_features, _ = self.text_encoder(self.token_ids, token_tensor, enable_pos_emb=self.enable_pos_emb)
            return text_features / text_features.norm(dim=-1, keepdim=True)

        chunks = []
        for start in range(0, len(idx), chunk_size):
            token_tensor = self.construct_token_tensors(idx[start : start + chunk_size])
            sub_feats, _ = self.text_encoder(self.token_ids, token_tensor, enable_pos_emb=self.enable_pos_emb)
            chunks.append(sub_feats / sub_feats.norm(dim=-1, keepdim=True))
        return torch.cat(chunks, dim=0)

    def forward(self, batch_img: torch.Tensor, idx: torch.Tensor, target_pairs=None):
        orig_batch_img, img_ft = self.visual(batch_img.type(self.clip.dtype))
        if self.training:
            text_features_norm = self._encode_pair_text(idx)
        else:
            cache_key = (idx.shape[0], int(idx[0, 0]), int(idx[0, 1]), int(idx[-1, 0]), int(idx[-1, 1]))
            if cache_key not in self._eval_text_cache:
                self._eval_text_cache[cache_key] = self._encode_pair_text(idx)
            text_features_norm = self._eval_text_cache[cache_key]

        logits_list = self.progressive_observe(img_ft.detach(), idx, target_pairs)

        orig_img_norm = orig_batch_img / orig_batch_img.norm(dim=-1, keepdim=True)
        logits_soft_prompt = self.clip.logit_scale.exp() * orig_img_norm @ text_features_norm.t()

        p_c = F.softmax(logits_soft_prompt, dim=-1)
        dot_step = torch.ones_like(p_c)
        for logit in logits_list:
            dot_step = dot_step * F.softmax(logit / self.config.tau, dim=-1)

        final_p = self.lamda * p_c + (1 - self.lamda) * dot_step
        return final_p, logits_soft_prompt, logits_list
