import copy
import json
import logging
import os

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from dataset import CompositionDataset
from evaluator import (
    Evaluator,
    compute_metrics,
    format_metrics,
    load_feasibility,
    predict_logits,
    threshold_with_feasibility,
)
from models import build_model
from options import mkdir, parse_config, set_seed

cudnn.benchmark = True


def main():
    config = parse_config()
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mkdir(config.save_path)
    logging.basicConfig(
        level=logging.INFO,
        filename=os.path.join(config.save_path, "eval.log"),
        filemode="w",
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    print(config)
    logging.info(config)

    test_dataset = CompositionDataset(
        config.dataset_path,
        phase="test",
        split="compositional-split-natural",
        open_world=config.open_world,
    )
    val_dataset = (
        None
        if config.test_only
        else CompositionDataset(
            config.dataset_path,
            phase="val",
            split="compositional-split-natural",
            open_world=config.open_world,
        )
    )

    classes = [c.replace(".", " ").lower() for c in test_dataset.objs]
    attributes = [a.replace(".", " ").lower() for a in test_dataset.attrs]
    offset = len(attributes)

    model = build_model(config, attributes=attributes, classes=classes, offset=offset, device=device)
    if not config.load_model:
        raise ValueError("Please specify a checkpoint via --load_model.")

    state_dict = torch.load(config.load_model, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    unseen_scores = load_feasibility(config) if config.open_world else None
    best_th = config.threshold
    val_stats = None

    if val_dataset is not None:
        print("Evaluating on validation set...")
        logging.info("Evaluating on validation set...")
        evaluator = Evaluator(logging, val_dataset)
        all_logits, all_attr_gt, all_obj_gt, all_pair_gt, _ = predict_logits(
            model, val_dataset, config, device=device, compute_val_loss=False
        )

        if config.open_world and best_th is None:
            seen_mask = val_dataset.seen_mask.to("cpu")
            min_f = float((unseen_scores + seen_mask * 10.0).min())
            max_f = float((unseen_scores - seen_mask * 10.0).max())
            thresholds = np.linspace(min_f, max_f, num=config.threshold_trials)
            best_auc = -1.0
            for th in thresholds:
                temp_logits = threshold_with_feasibility(
                    all_logits, seen_mask, threshold=float(th), feasibility=unseen_scores
                )
                stats = compute_metrics(
                    val_dataset, evaluator, temp_logits, all_attr_gt, all_obj_gt, all_pair_gt, config
                )
                if stats["AUC"] > best_auc:
                    best_auc = stats["AUC"]
                    best_th = float(th)
                    val_stats = copy.deepcopy(stats)
                    print(f"New best val AUC: {best_auc * 100:.2f} (threshold={best_th:.4f})")
                    logging.info(f"New best val AUC: {best_auc:.4f} (threshold={best_th:.4f})")
        else:
            if config.open_world and best_th is not None:
                print(f"Using open-world threshold: {best_th}")
                logging.info(f"Using open-world threshold: {best_th}")
                all_logits = threshold_with_feasibility(
                    all_logits, val_dataset.seen_mask.to("cpu"), threshold=best_th, feasibility=unseen_scores
                )
            val_stats = compute_metrics(
                val_dataset, evaluator, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, config
            )

        summary = format_metrics(val_stats)
        print(f"[VAL]  {summary}")
        logging.info(f"[VAL]  {summary}")

    print("Evaluating on test set...")
    logging.info("Evaluating on test set...")
    evaluator = Evaluator(logging, test_dataset)
    all_logits, all_attr_gt, all_obj_gt, all_pair_gt, _ = predict_logits(
        model, test_dataset, config, device=device, compute_val_loss=False
    )
    if config.open_world and best_th is not None:
        print(f"Using open-world threshold: {best_th}")
        logging.info(f"Using open-world threshold: {best_th}")
        all_logits = threshold_with_feasibility(
            all_logits, test_dataset.seen_mask.to("cpu"), threshold=best_th, feasibility=unseen_scores
        )
    test_stats = compute_metrics(
        test_dataset, evaluator, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, config
    )
    summary = format_metrics(test_stats)
    print(f"[TEST] {summary}")
    logging.info(f"[TEST] {summary}")

    if not config.no_save_json:
        results = {"val": val_stats, "test": test_stats}
        if best_th is not None:
            results["best_threshold"] = float(best_th)
        suffix = "open.calibrated.json" if config.open_world else "closed.json"
        out_path = os.path.join(config.save_path, f"eval_{config.dataset}_{suffix}")
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2)
        print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()
