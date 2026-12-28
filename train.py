import logging
import os
import pickle

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from dataset import CompositionDataset
from evaluator import Evaluator, compute_metrics, format_metrics, predict_logits
from losses import compute_loss
from models import build_model
from options import mkdir, parse_config, set_seed


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def evaluate_split(logger, model, dataset, config, device):
    model.eval()
    evaluator = Evaluator(logger, dataset)
    all_logits, all_attr_gt, all_obj_gt, all_pair_gt, loss_avg = predict_logits(
        model, dataset, config, device=device, compute_val_loss=True
    )
    stats = compute_metrics(dataset, evaluator, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, config)
    summary = format_metrics(stats)
    print(f"[{dataset.phase.upper()}] {summary}")
    logger.info(f"[{dataset.phase.upper()}] {summary}")
    model.train()
    return loss_avg, stats


def train_model(logger, model, optimizer, config, train_dataset, val_dataset, test_dataset, device, is_distributed: bool):
    is_main = (not is_distributed) or (dist.get_rank() == 0)

    sampler = DistributedSampler(train_dataset) if is_distributed else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
    )
    train_pairs = torch.tensor(
        [(train_dataset.attr2idx[a], train_dataset.obj2idx[o]) for a, o in train_dataset.train_pairs],
        device=device,
    )

    best_loss = float("inf")
    best_metric = -1.0
    best_ckpt_path = os.path.join(config.save_path, "best.pt")

    model.train()
    for epoch in range(config.epoch_start, config.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        epoch_losses = []
        pbar = tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch + 1:3d}/{config.epochs}", disable=not is_main)
        optimizer.zero_grad()

        for bid, batch in enumerate(pbar):
            batch_img = batch[0].to(device, non_blocking=True)
            batch_target = batch[-1].to(device, non_blocking=True)

            predict = model(batch_img, train_pairs, batch_target)
            raw_loss = compute_loss(predict, batch, config)
            (raw_loss / config.gradient_accumulation_steps).backward()

            if ((bid + 1) % config.gradient_accumulation_steps == 0) or (bid + 1 == len(train_loader)):
                optimizer.step()
                optimizer.zero_grad()

            epoch_losses.append(raw_loss.item())
            if is_main:
                pbar.set_postfix(loss=f"{np.mean(epoch_losses[-50:]):.4f}")

        scheduler.step()
        mean_loss = float(np.mean(epoch_losses))

        if is_main:
            msg = f"Epoch {epoch + 1} train loss: {mean_loss:.4f}"
            print(msg)
            logger.info(msg)

            if config.save_every_n > 0 and ((epoch + 1) % config.save_every_n == 0):
                torch.save(unwrap_model(model).state_dict(), os.path.join(config.save_path, f"epoch_{epoch + 1}.pt"))

            loss_avg, val_stats = evaluate_split(logger, model, val_dataset, config, device)
            logger.info(f"Val loss average: {loss_avg:.4f}")

            improved = (
                loss_avg < best_loss
                if config.best_model_metric == "best_loss"
                else val_stats[config.best_model_metric] > best_metric
            )
            if improved:
                if config.best_model_metric == "best_loss":
                    best_loss = loss_avg
                else:
                    best_metric = val_stats[config.best_model_metric]
                torch.save(unwrap_model(model).state_dict(), best_ckpt_path)
                evaluate_split(logger, model, test_dataset, config, device)

        if is_distributed:
            dist.barrier()

    if is_main:
        if config.save_model:
            torch.save(unwrap_model(model).state_dict(), os.path.join(config.save_path, "final.pt"))
        if os.path.isfile(best_ckpt_path):
            print("Final evaluation on Closed-World Test Set using best checkpoint:")
            logger.info("Final evaluation on Closed-World Test Set using best checkpoint:")
            unwrap_model(model).load_state_dict(torch.load(best_ckpt_path, map_location=device))
            evaluate_split(logger, model, test_dataset, config, device)


def main():
    config = parse_config()
    set_seed(config.seed)

    is_distributed = config.local_rank != -1 and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_distributed:
        torch.cuda.set_device(config.local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", config.local_rank)
        is_main = dist.get_rank() == 0
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True

    if is_main:
        mkdir(config.save_path)
        logging.basicConfig(
            level=logging.INFO,
            filename=os.path.join(config.save_path, "train.log"),
            filemode="w",
            format="%(asctime)s %(levelname)s: %(message)s",
        )
        print(config)
        logging.info(config)

    train_dataset = CompositionDataset(config.dataset_path, phase="train", split="compositional-split-natural")
    val_dataset = CompositionDataset(config.dataset_path, phase="val", split="compositional-split-natural")
    test_dataset = CompositionDataset(config.dataset_path, phase="test", split="compositional-split-natural")

    classes = [c.replace(".", " ").lower() for c in train_dataset.objs]
    attributes = [a.replace(".", " ").lower() for a in train_dataset.attrs]
    offset = len(attributes)

    model = build_model(config, attributes=attributes, classes=classes, offset=offset, device=device)
    if config.load_model and os.path.isfile(config.load_model):
        model.load_state_dict(torch.load(config.load_model, map_location=device))

    if is_distributed:
        model = DDP(model, device_ids=[config.local_rank], output_device=config.local_rank, find_unused_parameters=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    train_model(logging, model, optimizer, config, train_dataset, val_dataset, test_dataset, device, is_distributed)

    if is_main:
        with open(os.path.join(config.save_path, "config.pkl"), "wb") as fp:
            pickle.dump(config, fp)

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
