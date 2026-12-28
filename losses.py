import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    """Cross-entropy loss with uniform label smoothing."""

    def __init__(self, e: float = 0.01, reduction: str = "mean"):
        super().__init__()
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.e = e
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 2:
            raise ValueError(f"Expected 2D logits tensor, got shape {tuple(logits.shape)}")
        num_classes = logits.size(1)
        one_hot = torch.full_like(logits, self.e / num_classes)
        one_hot.scatter_(1, target.view(-1, 1), 1.0 - self.e + self.e / num_classes)
        loss = torch.sum(-self.log_softmax(logits) * one_hot, dim=1)
        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()
        return loss.mean()


def loss_plo_vlm(predict, target, config) -> torch.Tensor:
    """Loss for PLO-VLM (SOConditionAdapter): composition CE + state/object CE + observation BCE."""
    logits, logits_s, logits_o, logits_so = predict
    device = logits.device
    _, batch_attr, batch_obj, batch_target = target
    batch_attr = batch_attr.to(device)
    batch_obj = batch_obj.to(device)
    batch_target = batch_target.to(device)

    loss_comp = F.cross_entropy(logits, batch_target)
    loss_att = F.cross_entropy(logits_s, batch_attr)
    loss_obj = F.cross_entropy(logits_o, batch_obj)

    num_primitives = logits_so.shape[-1]
    batch_s = F.one_hot(batch_attr, num_classes=num_primitives)
    batch_o = F.one_hot(batch_obj + logits_s.shape[-1], num_classes=num_primitives)
    batch_so = (batch_s + batch_o).float()
    loss_obs = F.binary_cross_entropy_with_logits(logits_so, batch_so)

    obs_w = config.att_obj_w if config.obs_w is None else config.obs_w
    return loss_comp + config.att_obj_w * (loss_att + loss_obj) + obs_w * loss_obs


def loss_plo_llm(predict, target, config) -> torch.Tensor:
    """Loss for PLO-LLM (LLMSOSPAdapter): soft-prompt CE + progressive step losses."""
    _, logits, logits_list = predict
    device = logits.device
    _, _, _, batch_target = target
    batch_target = batch_target.to(device)

    loss = F.cross_entropy(logits, batch_target)
    num_steps = len(logits_list)
    for step_logits in logits_list:
        if config.label_smooth:
            step_e = config.ls_e / num_steps
            step_loss = LabelSmoothingLoss(e=step_e)(step_logits, batch_target)
        else:
            step_loss = F.cross_entropy(step_logits, batch_target)
        loss = loss + config.llm_w * step_loss / num_steps
    return loss


def loss_state_cdi(predict, target, config) -> torch.Tensor:
    """Loss for State-first ablation (StateConditionAdapter)."""
    logits, logits_s, logits_o, logits_att = predict
    device = logits.device
    _, batch_attr, batch_obj, batch_target = target
    batch_attr = batch_attr.to(device)
    batch_obj = batch_obj.to(device)
    batch_target = batch_target.to(device)

    batch_s = F.one_hot(batch_attr, num_classes=logits_att.shape[-1]).float()
    obs_w = config.att_obj_w if config.obs_w is None else config.obs_w
    return (
        F.cross_entropy(logits, batch_target)
        + config.att_obj_w * (F.cross_entropy(logits_s, batch_attr) + F.cross_entropy(logits_o, batch_obj))
        + obs_w * F.binary_cross_entropy_with_logits(logits_att, batch_s)
    )


def loss_obj_cdi(predict, target, config) -> torch.Tensor:
    """Loss for Object-first ablation (ObjectConditionAdapter)."""
    logits, logits_s, logits_o, logits_obj = predict
    device = logits.device
    _, batch_attr, batch_obj, batch_target = target
    batch_attr = batch_attr.to(device)
    batch_obj = batch_obj.to(device)
    batch_target = batch_target.to(device)

    batch_o = F.one_hot(batch_obj, num_classes=logits_obj.shape[-1]).float()
    obs_w = config.att_obj_w if config.obs_w is None else config.obs_w
    return (
        F.cross_entropy(logits, batch_target)
        + config.att_obj_w * (F.cross_entropy(logits_s, batch_attr) + F.cross_entropy(logits_o, batch_obj))
        + obs_w * F.binary_cross_entropy_with_logits(logits_obj, batch_o)
    )


def compute_loss(predict, target, config) -> torch.Tensor:
    if config.model in ("PLO-VLM", "SOcdiAdap"):
        return loss_plo_vlm(predict, target, config)
    if config.model in ("PLO-LLM", "LLMSOSPAdap"):
        return loss_plo_llm(predict, target, config)
    if config.model in ("PLO-VLM-State", "StateCdiAdap"):
        return loss_state_cdi(predict, target, config)
    if config.model in ("PLO-VLM-Obj", "ObjectCdiAdap"):
        return loss_obj_cdi(predict, target, config)
    raise ValueError(f"Unsupported model for loss computation: {config.model}")
