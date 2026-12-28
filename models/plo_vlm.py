import clip
import torch
import torch.nn as nn
from einops import rearrange

from clip_modules.model_loader import load
from models.blocks import CrossResidualAttentionBlock, CustomTextEncoder


class SOConditionAdapter(nn.Module):
    """PLO-VLM: Progressive Language-based Observations with adaptive state/object conditioning."""

    def __init__(self, config, attributes, classes, offset: int, device):
        super().__init__()
        self.device = device
        self.config = config
        self.attributes = attributes
        self.classes = classes
        self.offset = offset
        self.enable_pos_emb = True
        self.dtype = torch.float32

        clip_model, self.preprocess = load(
            config.clip_model,
            device=self.device,
            context_length=config.context_length,
            ada=config.use_adapter,
        )
        self.clip = clip_model.to(self.device)
        self.attr_dropout = nn.Dropout(config.attr_dropout)
        self.token_ids, self.obj_token_ids, soft_att_obj, ctx_vectors = self.construct_soft_prompt()
        self.text_encoder = CustomTextEncoder(self.clip, self.dtype)

        for p in self.parameters():
            p.requires_grad = False

        self.soft_att_obj = nn.Parameter(soft_att_obj.detach().to(self.device))
        self.soft_prompt = nn.Parameter(ctx_vectors.detach().to(self.device))
        self.weight = config.res_w

        self.att_txt2img_transform_layer1 = nn.Linear(config.width_txt, config.width_img)
        self.obj_txt2img_transform_layer1 = nn.Linear(config.width_txt, config.width_img)
        self.att_txt2img_transform_layer2 = nn.Linear(config.context_length, config.patch)
        self.obj_txt2img_transform_layer2 = nn.Linear(config.context_length, config.patch)
        self.crossblock_attimg = CrossResidualAttentionBlock(config.width_img, config.width_img // 64)
        self.crossblock_objimg = CrossResidualAttentionBlock(config.width_img, config.width_img // 64)
        self.dropout = nn.Dropout(0.3)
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
        obj_token_ids = clip.tokenize("a photo of x", context_length=self.config.context_length).to(self.device)

        tokenized = torch.cat(
            [
                clip.tokenize(tok, context_length=self.config.context_length)
                for tok in self.attributes + self.classes + ["object"]
            ]
        )
        orig_token_embedding = self.clip.token_embedding(tokenized.to(self.device))

        soft_att_obj = torch.zeros(
            (len(self.attributes) + len(self.classes) + 1, orig_token_embedding.size(-1)),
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
        return token_ids, obj_token_ids, soft_att_obj, ctx_vectors

    def construct_token_tensors(self, pair_idx: torch.Tensor):
        attr_idx, obj_idx = pair_idx[:, 0], pair_idx[:, 1]
        class_token_ids = self.token_ids.expand(len(pair_idx), -1)
        att_token_ids = self.token_ids.expand(len(self.attributes), -1)
        obj_token_ids = self.token_ids.expand(len(self.classes), -1)

        token_tensor = self.clip.token_embedding(class_token_ids.to(self.device)).type(self.clip.dtype)
        att_token_tensor = self.clip.token_embedding(att_token_ids.to(self.device)).type(self.clip.dtype)
        obj_token_tensor = self.clip.token_embedding(obj_token_ids.to(self.device)).type(self.clip.dtype)

        soft_att_obj = self.attr_dropout(self.soft_att_obj)
        eos_idx = int(self.token_ids[0].argmax())
        obj_eos_idx = int(self.obj_token_ids[0].argmax())

        token_tensor[:, eos_idx - 2, :] = soft_att_obj[attr_idx].type(self.clip.dtype)
        token_tensor[:, eos_idx - 1, :] = soft_att_obj[obj_idx + self.offset].type(self.clip.dtype)

        att_indices = torch.arange(len(self.attributes), device=self.device)
        obj_indices = torch.arange(len(self.classes), device=self.device) + self.offset
        att_token_tensor[:, eos_idx - 2, :] = soft_att_obj[att_indices].type(self.clip.dtype)
        att_token_tensor[:, eos_idx - 1, :] = soft_att_obj[-1].type(self.clip.dtype)
        obj_token_tensor[:, obj_eos_idx - 1, :] = soft_att_obj[obj_indices].type(self.clip.dtype)

        ctx = self.soft_prompt.type(self.clip.dtype)
        token_tensor[:, 1 : len(self.soft_prompt) + 1, :] = ctx
        att_token_tensor[:, 1 : len(self.soft_prompt) + 1, :] = ctx
        obj_token_tensor[:, 1 : len(self.soft_prompt) + 1, :] = ctx
        return token_tensor, att_token_tensor, obj_token_tensor

    def visual(self, x: torch.Tensor):
        x = self.clip.visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_token = self.clip.visual.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.clip.visual.positional_embedding.to(x.dtype)
        x = self.clip.visual.ln_pre(x)

        img_feature = self.clip.visual.transformer(x.permute(1, 0, 2))  # LND
        pooled = self.ft_to_logit(img_feature)
        return pooled, img_feature

    def ft_to_logit(self, img_feature: torch.Tensor) -> torch.Tensor:
        x = img_feature.permute(1, 0, 2)  # LND -> NLD
        x = self.clip.visual.ln_post(x[:, 0, :])
        if self.clip.visual.proj is not None:
            x = x @ self.clip.visual.proj
        return x

    def att_txt2img(self, x: torch.Tensor) -> torch.Tensor:
        x = self.att_txt2img_transform_layer1(x)
        x = rearrange(x, "t l c -> c l t")
        x = self.att_txt2img_transform_layer2(x)
        x = self.dropout(x)
        return x.permute(2, 1, 0)

    def obj_txt2img(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obj_txt2img_transform_layer1(x)
        x = rearrange(x, "t l c -> c l t")
        x = self.obj_txt2img_transform_layer2(x)
        x = self.dropout(x)
        return x.permute(2, 1, 0)

    def progressive_observe(self, img_ft, att_txt_ft, obj_txt_ft, att_text_features, obj_text_features):
        att_obj_text_features = torch.cat([att_text_features, obj_text_features], dim=0)
        batch_img = self.ft_to_logit(img_ft)
        batch_img_norm = batch_img / batch_img.norm(dim=-1, keepdim=True)
        att_obj_text_norm = att_obj_text_features / att_obj_text_features.norm(dim=-1, keepdim=True)
        logits_att_obj = (self.clip.logit_scale.exp() * batch_img_norm @ att_obj_text_norm.t()).detach()

        att_obj_idxs = torch.argmax(logits_att_obj, dim=-1)
        filter_att = att_obj_idxs < len(self.attributes)
        filter_obj = ~filter_att

        updated_img = batch_img.clone()

        if filter_att.any():
            att_img_ft = img_ft[:, filter_att, :]
            att_first_txt = att_txt_ft[:, att_obj_idxs[filter_att], :]
            att_t2i = self.att_txt2img(att_first_txt)
            att_cs_img = self.crossblock_attimg(att_img_ft, att_t2i)
            att_logit = self.ft_to_logit(att_cs_img.type(self.clip.dtype))
            updated_img[filter_att] = self.weight * batch_img[filter_att] + (1 - self.weight) * att_logit

        if filter_obj.any():
            obj_img_ft = img_ft[:, filter_obj, :]
            obj_first_txt = obj_txt_ft[:, att_obj_idxs[filter_obj] - self.offset, :]
            obj_t2i = self.obj_txt2img(obj_first_txt)
            obj_cs_img = self.crossblock_objimg(obj_img_ft, obj_t2i)
            obj_logit = self.ft_to_logit(obj_cs_img.type(self.clip.dtype))
            updated_img[filter_obj] = self.weight * batch_img[filter_obj] + (1 - self.weight) * obj_logit

        return updated_img, logits_att_obj

    def _encode_pairs(self, idx: torch.Tensor, chunk_size: int = 2048):
        if self.training or len(idx) <= chunk_size:
            token_tensor, att_token_tensor, obj_token_tensor = self.construct_token_tensors(idx)
            text_features, _ = self.text_encoder(self.token_ids, token_tensor, enable_pos_emb=self.enable_pos_emb)
            att_text_features, att_txt_ft = self.text_encoder(
                self.token_ids, att_token_tensor, enable_pos_emb=self.enable_pos_emb
            )
            obj_text_features, obj_txt_ft = self.text_encoder(
                self.obj_token_ids, obj_token_tensor, enable_pos_emb=self.enable_pos_emb
            )
            return text_features, att_text_features, att_txt_ft, obj_text_features, obj_txt_ft

        # Chunked encoding for large Open-World pair sets (e.g., C-GQA 278k pairs).
        _, att_token_tensor, obj_token_tensor = self.construct_token_tensors(idx[:1])
        att_text_features, att_txt_ft = self.text_encoder(
            self.token_ids, att_token_tensor, enable_pos_emb=self.enable_pos_emb
        )
        obj_text_features, obj_txt_ft = self.text_encoder(
            self.obj_token_ids, obj_token_tensor, enable_pos_emb=self.enable_pos_emb
        )
        text_chunks = []
        for start in range(0, len(idx), chunk_size):
            sub_idx = idx[start : start + chunk_size]
            token_tensor, _, _ = self.construct_token_tensors(sub_idx)
            sub_feats, _ = self.text_encoder(self.token_ids, token_tensor, enable_pos_emb=self.enable_pos_emb)
            text_chunks.append(sub_feats)
        return torch.cat(text_chunks, dim=0), att_text_features, att_txt_ft, obj_text_features, obj_txt_ft

    def forward(self, batch_img: torch.Tensor, idx: torch.Tensor, target_pairs=None):
        _, img_ft = self.visual(batch_img.type(self.clip.dtype))

        if self.training:
            text_features, att_text_features, att_txt_ft, obj_text_features, obj_txt_ft = self._encode_pairs(idx)
            text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
            att_text_norm = att_text_features / att_text_features.norm(dim=-1, keepdim=True)
            obj_text_norm = obj_text_features / obj_text_features.norm(dim=-1, keepdim=True)
        else:
            cache_key = (idx.shape[0], int(idx[0, 0]), int(idx[0, 1]), int(idx[-1, 0]), int(idx[-1, 1]))
            if cache_key not in self._eval_text_cache:
                text_features, att_text_features, att_txt_ft, obj_text_features, obj_txt_ft = self._encode_pairs(idx)
                self._eval_text_cache[cache_key] = (
                    text_features / text_features.norm(dim=-1, keepdim=True),
                    att_text_features,
                    att_txt_ft,
                    obj_text_features,
                    obj_txt_ft,
                    att_text_features / att_text_features.norm(dim=-1, keepdim=True),
                    obj_text_features / obj_text_features.norm(dim=-1, keepdim=True),
                )
            (
                text_features_norm,
                att_text_features,
                att_txt_ft,
                obj_text_features,
                obj_txt_ft,
                att_text_norm,
                obj_text_norm,
            ) = self._eval_text_cache[cache_key]

        new_batch_img, logits_att_obj = self.progressive_observe(
            img_ft, att_txt_ft, obj_txt_ft, att_text_features, obj_text_features
        )
        new_img_norm = new_batch_img / new_batch_img.norm(dim=-1, keepdim=True)
        scale = self.clip.logit_scale.exp()

        logits = scale * new_img_norm @ text_features_norm.t()
        logits_att = scale * new_img_norm @ att_text_norm.t()
        logits_obj = scale * new_img_norm @ obj_text_norm.t()
        return logits, logits_att, logits_obj, logits_att_obj
