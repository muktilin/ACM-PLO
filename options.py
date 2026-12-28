import argparse
import os
import random

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))

YML_PATH = {
    "mit-states": os.path.join(REPO_ROOT, "configs", "mit-states.yml"),
    "ut-zappos": os.path.join(REPO_ROOT, "configs", "ut-zappos.yml"),
    "cgqa": os.path.join(REPO_ROOT, "configs", "cgqa.yml"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Progressive Language-based Observations (PLO) for CZSL")

    # Dataset & paths
    parser.add_argument("--dataset", type=str, default="mit-states", choices=["mit-states", "ut-zappos", "cgqa"])
    parser.add_argument("--dataset_path", type=str, default=None, help="Root directory of the dataset")
    parser.add_argument("--prompt_dir", type=str, default=os.path.join(REPO_ROOT, "assets", "prompts"))
    parser.add_argument("--feasibility_path", type=str, default=None, help="Path to feasibility_<dataset>.pt")
    parser.add_argument("--save_path", type=str, default="outputs/exp", help="Output directory for logs & checkpoints")
    parser.add_argument("--load_model", type=str, default=None, help="Checkpoint path for evaluation or resuming")

    # Model architecture
    parser.add_argument(
        "--model",
        type=str,
        default="PLO-VLM",
        choices=[
            "PLO-VLM",
            "PLO-LLM",
            "PLO-VLM-State",
            "PLO-VLM-Obj",
            "SOcdiAdap",
            "LLMSOSPAdap",
            "StateCdiAdap",
            "ObjectCdiAdap",
        ],
    )
    parser.add_argument("--clip_model", type=str, default="ViT-L/14")
    parser.add_argument("--context_length", type=int, default=8)
    parser.add_argument("--patch", type=int, default=257, help="Number of visual tokens (257 for ViT-L/14)")
    parser.add_argument("--attr_dropout", type=float, default=0.3)
    parser.add_argument("--res_w", type=float, default=0.8, help="Residual fusion weight between original and updated visual features")
    parser.add_argument("--use_adapter", action="store_true", default=False, help="Enable visual adapters inside CLIP")
    parser.add_argument("--no_adapter", action="store_true", default=False, help="Disable visual adapters inside CLIP")

    # PLO-specific hyperparameters
    parser.add_argument("--att_obj_w", type=float, default=0.01, help="Weight of auxiliary state/object cross-entropy losses")
    parser.add_argument("--obs_w", type=float, default=None, help="Weight of first-step observation BCE loss (defaults to att_obj_w)")
    parser.add_argument("--level", type=int, default=4, help="Number of progressive LLM observation steps (PLO-LLM)")
    parser.add_argument("--lamda", type=float, default=0.7, help="Mixing weight between soft-prompt and progressive predictions (PLO-LLM)")
    parser.add_argument("--llm_w", type=float, default=1.0, help="Weight of progressive LLM step losses")
    parser.add_argument("--tau", type=float, default=1.0, help="Temperature for progressive probability aggregation")
    parser.add_argument("--label_smooth", action="store_true", default=False, help="Use progressive label smoothing in PLO-LLM")
    parser.add_argument("--ls_e", type=float, default=0.2, help="Base label smoothing factor")

    # Optimization & training
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=1.0e-5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epoch_start", type=int, default=0)
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--lr_step_size", type=int, default=3)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--best_model_metric", type=str, default="best_hm", choices=["best_hm", "AUC", "best_unseen", "best_seen", "best_loss"])
    parser.add_argument("--save_every_n", type=int, default=5)
    parser.add_argument("--save_model", action="store_true", default=False)
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=-1)

    # Evaluation
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--open_world", action="store_true", default=False, help="Evaluate under Open-World CZSL")
    parser.add_argument("--test_only", action="store_true", default=False, help="Skip validation pass during eval (uses --threshold in OW)")
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--bias", type=float, default=1e3)
    parser.add_argument("--threshold", type=float, default=None, help="Feasibility threshold for Open-World evaluation")
    parser.add_argument("--threshold_trials", type=int, default=50)
    parser.add_argument("--no_save_json", action="store_true", default=False, help="Do not write metrics JSON next to checkpoint")

    return parser


def _flatten_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    flat = {}
    for k, v in data.items():
        if isinstance(v, dict):
            flat.update(v)
        else:
            flat[k] = v
    return flat


def parse_config(argv=None):
    """Parse CLI flags while applying configs/default.yml and configs/<dataset>.yml for unspecified arguments."""
    parser = build_parser()
    # First parse with empty defaults to detect which flags were explicitly passed on CLI.
    cli_args = parser.parse_args(argv)

    default_cfg = _flatten_yaml(os.path.join(REPO_ROOT, "configs", "default.yml"))
    dataset_cfg = _flatten_yaml(YML_PATH[cli_args.dataset])
    merged = {**default_cfg, **dataset_cfg}

    # Detect explicit CLI flags by parsing against a sentinel parser.
    sentinel_parser = build_parser()
    for action in sentinel_parser._actions:
        if action.dest != "help":
            action.default = argparse.SUPPRESS
    explicit = vars(sentinel_parser.parse_args(argv))

    for key, val in merged.items():
        if key not in explicit or explicit[key] is None:
            setattr(cli_args, key, val)

    # Apply explicit CLI overrides (including booleans like --use_adapter / --no_adapter)
    for key, val in explicit.items():
        setattr(cli_args, key, val)

    if cli_args.no_adapter:
        cli_args.use_adapter = False

    if cli_args.dataset_path is None:
        cli_args.dataset_path = os.path.join("data", cli_args.dataset)

    if "LOCAL_RANK" in os.environ and cli_args.local_rank == -1:
        cli_args.local_rank = int(os.environ["LOCAL_RANK"])

    return cli_args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mkdir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)
