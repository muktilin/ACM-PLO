import torch

from models.plo_vlm import SOConditionAdapter


class StateConditionAdapter(SOConditionAdapter):
    """Ablation variant of PLO-VLM that always observes state (attribute) first."""

    def progressive_observe(self, img_ft, att_txt_ft, obj_txt_ft, att_text_features, obj_text_features):
        batch_img = self.ft_to_logit(img_ft)
        batch_img_norm = batch_img / batch_img.norm(dim=-1, keepdim=True)
        att_text_norm = att_text_features / att_text_features.norm(dim=-1, keepdim=True)
        logits_att = (self.clip.logit_scale.exp() * batch_img_norm @ att_text_norm.t()).detach()

        att_idxs = torch.argmax(logits_att, dim=-1)
        att_first_txt = att_txt_ft[:, att_idxs, :]
        att_t2i = self.att_txt2img(att_first_txt)
        att_cs_img = self.crossblock_attimg(img_ft, att_t2i)
        att_logit = self.ft_to_logit(att_cs_img.type(self.clip.dtype))

        updated_img = self.weight * batch_img + (1 - self.weight) * att_logit
        return updated_img, logits_att


class ObjectConditionAdapter(SOConditionAdapter):
    """Ablation variant of PLO-VLM that always observes object first."""

    def progressive_observe(self, img_ft, att_txt_ft, obj_txt_ft, att_text_features, obj_text_features):
        batch_img = self.ft_to_logit(img_ft)
        batch_img_norm = batch_img / batch_img.norm(dim=-1, keepdim=True)
        obj_text_norm = obj_text_features / obj_text_features.norm(dim=-1, keepdim=True)
        logits_obj = (self.clip.logit_scale.exp() * batch_img_norm @ obj_text_norm.t()).detach()

        obj_idxs = torch.argmax(logits_obj, dim=-1)
        obj_first_txt = obj_txt_ft[:, obj_idxs, :]
        obj_t2i = self.obj_txt2img(obj_first_txt)
        obj_cs_img = self.crossblock_objimg(img_ft, obj_t2i)
        obj_logit = self.ft_to_logit(obj_cs_img.type(self.clip.dtype))

        updated_img = self.weight * batch_img + (1 - self.weight) * obj_logit
        return updated_img, logits_obj
