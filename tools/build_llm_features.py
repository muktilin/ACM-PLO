"""Precompute CLIP text features (`*-llm_prompts_ft*.npy`) from LLM progressive prompt files."""

import argparse
import os
import sys

import clip
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from clip_modules.model_loader import load


def main():
    parser = argparse.ArgumentParser(description="Extract CLIP text features for PLO-LLM prompts.")
    parser.add_argument("--prompt_file", type=str, required=True, help="Input <dataset>-llm_prompts[_open].npy")
    parser.add_argument("--output", type=str, default=None, help="Output feature .npy path")
    parser.add_argument("--clip_model", type=str, default="ViT-L/14")
    parser.add_argument("--context_length", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    output_path = args.output or args.prompt_file.replace("-llm_prompts", "-llm_prompts_ft")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_model, _ = load(args.clip_model, device=device, context_length=args.context_length, ada=False)
    clip_model.eval()

    prompts = np.load(args.prompt_file, allow_pickle=True)
    level_ft_list = []

    with torch.no_grad():
        for level_idx, level_dict in enumerate(prompts):
            keys = list(level_dict.keys())
            texts = [level_dict[k] for k in keys]
            feat_dict = {}
            for start in tqdm(range(0, len(keys), args.batch_size), desc=f"Level {level_idx + 1}/{len(prompts)}"):
                batch_keys = keys[start : start + args.batch_size]
                batch_texts = texts[start : start + args.batch_size]
                tokens = clip.tokenize(batch_texts, context_length=args.context_length, truncate=True).to(device)
                feats = clip_model.encode_text(tokens).float().cpu().numpy()
                for k, vec in zip(batch_keys, feats):
                    feat_dict[k] = vec[None, :]
            level_ft_list.append(feat_dict)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.save(output_path, np.array(level_ft_list, dtype=object))
    print(f"Saved {len(level_ft_list)} levels of features to {output_path}")


if __name__ == "__main__":
    main()
