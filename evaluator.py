import copy
import os

import numpy as np
import torch
from scipy.stats import hmean
from torch.utils.data import DataLoader
from tqdm import tqdm

from losses import compute_loss


class Evaluator:
    """Standard CZSL evaluator computing Seen, Unseen, Harmonic Mean (HM), and AUC."""

    def __init__(self, logger, dset, model=None):
        self.dset = dset
        self.logger = logger

        pairs = [(dset.attr2idx[attr], dset.obj2idx[obj]) for attr, obj in dset.pairs]
        self.train_pairs = [(dset.attr2idx[attr], dset.obj2idx[obj]) for attr, obj in dset.train_pairs]
        self.pairs = torch.LongTensor(pairs)

        if dset.phase == "train":
            msg = "Evaluating with train pairs"
            test_pair_set = set(dset.train_pairs)
        elif dset.phase == "val":
            msg = "Evaluating with validation pairs"
            test_pair_set = set(dset.val_pairs + dset.train_pairs)
        else:
            msg = "Evaluating with test pairs"
            test_pair_set = set(dset.test_pairs + dset.train_pairs)

        print(msg)
        if self.logger is not None:
            self.logger.info(msg)

        if dset.open_world:
            masks = [1 for _ in dset.pairs]
        else:
            masks = [1 if pair in test_pair_set else 0 for pair in dset.pairs]
        self.closed_mask = torch.BoolTensor(masks)

        seen_pair_set = set(dset.train_pairs)
        self.seen_mask = torch.BoolTensor([1 if pair in seen_pair_set else 0 for pair in dset.pairs])
        self.score_model = self.score_manifold_model

    def generate_predictions(self, scores, obj_truth, bias: float = 0.0, topk: int = 1):
        def _topk_preds(_scores):
            _, pair_pred = _scores.topk(topk, dim=1)
            pair_pred = pair_pred.contiguous().view(-1)
            attr_pred = self.pairs[pair_pred][:, 0].view(-1, topk)
            obj_pred = self.pairs[pair_pred][:, 1].view(-1, topk)
            return attr_pred, obj_pred

        orig_scores = scores.clone()
        seen_mask = self.seen_mask.unsqueeze(0).expand_as(scores)
        scores = scores.clone()
        scores[~seen_mask] += bias

        closed_mask = self.closed_mask.unsqueeze(0).expand_as(scores)
        closed_scores = scores.clone()
        closed_scores[~closed_mask] = -1e10
        closed_orig_scores = orig_scores.clone()
        closed_orig_scores[~closed_mask] = -1e10

        return {
            "open": _topk_preds(scores),
            "unbiased_open": _topk_preds(orig_scores),
            "closed": _topk_preds(closed_scores),
            "unbiased_closed": _topk_preds(closed_orig_scores),
        }

    def score_manifold_model(self, scores, obj_truth, bias: float = 0.0, topk: int = 1):
        scores = torch.stack([scores[(attr, obj)].to("cpu") for attr, obj in self.dset.pairs], dim=1)
        orig_scores = scores.clone()
        results = self.generate_predictions(scores, obj_truth, bias=bias, topk=topk)
        results["scores"] = orig_scores
        return results

    def score_fast_model(self, scores, obj_truth, bias: float = 0.0, topk: int = 1):
        seen_mask = self.seen_mask.unsqueeze(0).expand_as(scores)
        scores[~seen_mask] += bias
        closed_mask = self.closed_mask.unsqueeze(0).expand_as(scores)
        scores[~closed_mask] = -1e10

        _, pair_pred = scores.topk(topk, dim=1)
        pair_pred = pair_pred.contiguous().view(-1)
        attr_pred = self.pairs[pair_pred][:, 0].view(-1, topk)
        obj_pred = self.pairs[pair_pred][:, 1].view(-1, topk)
        return {"closed": (attr_pred, obj_pred)}

    def evaluate_predictions(self, predictions, attr_truth, obj_truth, pair_truth, allpred, topk: int = 1):
        attr_truth = attr_truth.to("cpu")
        obj_truth = obj_truth.to("cpu")
        pair_truth = pair_truth.to("cpu")

        train_pair_set = set(self.train_pairs)
        pairs = list(zip(attr_truth.tolist(), obj_truth.tolist()))
        seen_ind = torch.LongTensor([i for i, p in enumerate(pairs) if p in train_pair_set])
        unseen_ind = torch.LongTensor([i for i, p in enumerate(pairs) if p not in train_pair_set])

        def _process(_scores):
            attr_match = attr_truth.unsqueeze(1).repeat(1, topk) == _scores[0][:, :topk]
            obj_match = obj_truth.unsqueeze(1).repeat(1, topk) == _scores[1][:, :topk]
            match = (attr_match & obj_match).any(1).float()
            attr_match = attr_match.any(1).float()
            obj_match = obj_match.any(1).float()
            return attr_match, obj_match, match, match[seen_ind], match[unseen_ind]

        stats = {}
        for prefix, key in (("closed", "closed"), ("closed_ub", "unbiased_closed")):
            attr_m, obj_m, match, seen_m, unseen_m = _process(predictions[key])
            stats[f"{prefix}_attr_match"] = attr_m
            stats[f"{prefix}_obj_match"] = obj_m
            stats[f"{prefix}_match"] = match
            stats[f"{prefix}_seen_match"] = seen_m
            stats[f"{prefix}_unseen_match"] = unseen_m

        scores = predictions["scores"]
        correct_scores = scores[torch.arange(scores.shape[0]), pair_truth][unseen_ind]
        max_seen_scores = scores[unseen_ind][:, self.seen_mask].topk(topk, dim=1)[0][:, topk - 1]
        unseen_score_diff = max_seen_scores - correct_scores

        unseen_matches = stats["closed_unseen_match"].bool()
        correct_unseen_score_diff = torch.sort(unseen_score_diff[unseen_matches] - 1e-4)[0]

        magic_binsize = 20
        bias_skip = max(len(correct_unseen_score_diff) // magic_binsize, 1)
        biaslist = correct_unseen_score_diff[::bias_skip]

        seen_match_max = float(stats["closed_seen_match"].mean())
        unseen_match_max = float(stats["closed_unseen_match"].mean())
        seen_accuracy, unseen_accuracy = [], []

        base_scores = torch.stack([allpred[(attr, obj)].to("cpu") for attr, obj in self.dset.pairs], dim=1)
        for bias in biaslist:
            res = self.score_fast_model(base_scores.clone(), obj_truth, bias=bias, topk=topk)["closed"]
            _, _, _, seen_m, unseen_m = _process(res)
            seen_accuracy.append(float(seen_m.mean()))
            unseen_accuracy.append(float(unseen_m.mean()))

        seen_accuracy.append(seen_match_max)
        unseen_accuracy.append(unseen_match_max)
        seen_accuracy = np.array(seen_accuracy)
        unseen_accuracy = np.array(unseen_accuracy)
        area = float(np.trapz(seen_accuracy, unseen_accuracy))

        for key in list(stats.keys()):
            stats[key] = float(stats[key].mean())

        try:
            harmonic_mean = hmean([seen_accuracy, unseen_accuracy], axis=0)
        except Exception:
            harmonic_mean = np.zeros_like(seen_accuracy)

        max_hm = float(np.max(harmonic_mean))
        idx = int(np.argmax(harmonic_mean))
        bias_term = 1e3 if idx == len(biaslist) else float(biaslist[idx])

        stats["biasterm"] = bias_term
        stats["best_unseen"] = float(np.max(unseen_accuracy))
        stats["best_seen"] = float(np.max(seen_accuracy))
        stats["AUC"] = area
        stats["hm_unseen"] = float(unseen_accuracy[idx])
        stats["hm_seen"] = float(seen_accuracy[idx])
        stats["best_hm"] = max_hm
        return stats


def threshold_with_feasibility(logits, seen_mask, threshold=None, feasibility=None):
    """Zero out infeasible unseen compositions in Open-World CZSL."""
    score = copy.deepcopy(logits)
    mask = (feasibility >= threshold).float()
    return score * (mask + seen_mask)


def predict_logits(model, dataset, config, device, compute_val_loss: bool = True):
    """Run forward pass over dataset and collect composition prediction logits."""
    model.eval()
    attr2idx = dataset.attr2idx
    obj2idx = dataset.obj2idx
    pairs = torch.tensor([(attr2idx[attr], obj2idx[obj]) for attr, obj in dataset.pairs], device=device)

    dataloader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=getattr(config, "num_workers", 4),
        pin_memory=(str(device) != "cpu"),
    )

    all_logits = []
    all_attr_gt, all_obj_gt, all_pair_gt = [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for data in tqdm(dataloader, total=len(dataloader), desc=f"Evaluating ({dataset.phase})"):
            batch_img = data[0].to(device)
            predict = model(batch_img, pairs)
            logits = predict[0]

            if compute_val_loss and not dataset.open_world:
                total_loss += float(compute_loss(predict, data, config).item())

            all_logits.append(logits.cpu())
            all_attr_gt.append(data[1])
            all_obj_gt.append(data[2])
            all_pair_gt.append(data[3])

    all_logits = torch.cat(all_logits, dim=0)
    all_attr_gt = torch.cat(all_attr_gt).to("cpu")
    all_obj_gt = torch.cat(all_obj_gt).to("cpu")
    all_pair_gt = torch.cat(all_pair_gt).to("cpu")
    loss_avg = total_loss / max(len(dataloader), 1)
    return all_logits, all_attr_gt, all_obj_gt, all_pair_gt, loss_avg


def compute_metrics(dataset, evaluator, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, config):
    all_pred_dict = {pair: all_logits[:, i].float() for i, pair in enumerate(dataset.pairs)}
    results = evaluator.score_model(all_pred_dict, all_obj_gt, bias=1e3, topk=config.topk)

    attr_acc = float(torch.mean((results["unbiased_closed"][0][:, 0] == all_attr_gt).float()))
    obj_acc = float(torch.mean((results["unbiased_closed"][1][:, 0] == all_obj_gt).float()))

    stats = evaluator.evaluate_predictions(
        results, all_attr_gt, all_obj_gt, all_pair_gt, all_pred_dict, topk=config.topk
    )
    stats["attr_acc"] = attr_acc
    stats["obj_acc"] = obj_acc
    return stats


def format_metrics(stats: dict) -> str:
    keys = ["best_seen", "best_unseen", "best_hm", "AUC", "attr_acc", "obj_acc"]
    return " | ".join(f"{k}: {stats[k] * 100:.2f}" for k in keys if k in stats)


def load_feasibility(config) -> torch.Tensor:
    path = config.feasibility_path or os.path.join(
        os.path.dirname(config.dataset_path.rstrip("/\\")), f"feasibility_{config.dataset}.pt"
    )
    if not os.path.isfile(path):
        alt = os.path.join("data", f"feasibility_{config.dataset}.pt")
        if os.path.isfile(alt):
            path = alt
        else:
            raise FileNotFoundError(
                f"Open-world feasibility file not found at '{path}' or '{alt}'. "
                f"Generate it with tools/compute_feasibility.py or pass --feasibility_path."
            )
    return torch.load(path, map_location="cpu")["feasibility"]
