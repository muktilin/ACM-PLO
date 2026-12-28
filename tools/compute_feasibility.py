"""Compute GloVe-based Open-World feasibility scores (`feasibility_<dataset>.pt`)."""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from dataset import CompositionDataset


def load_glove_vectors(glove_path: str) -> dict:
    vectors = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    return vectors


def load_glove_embeddings(vocab, glove_path: str) -> torch.Tensor:
    glove = load_glove_vectors(glove_path)
    custom_map = {
        "faux.fur": "fake_fur",
        "faux.leather": "fake_leather",
        "full.grain.leather": "thick_leather",
        "hair.calf": "hair_leather",
        "patent.leather": "shiny_leather",
        "boots.ankle": "ankle_boots",
        "boots.knee.high": "knee_high_boots",
        "boots.mid-calf": "midcalf_boots",
        "shoes.boat.shoes": "boat_shoes",
        "shoes.clogs.and.mules": "clogs_shoes",
        "shoes.flats": "flats_shoes",
        "shoes.heels": "heels",
        "shoes.loafers": "loafers",
        "shoes.oxfords": "oxford_shoes",
        "shoes.sneakers.and.athletic.shoes": "sneakers",
        "traffic_light": "trafic_light",
        "trash_can": "trashcan",
        "dry-erase_board": "dry_erase_board",
        "black_and_white": "black_white",
        "eiffel_tower": "tower",
        "nubuck": "grainy_leather",
    }
    embeds = []
    for token in vocab:
        word = custom_map.get(token, token)
        if "_" in word:
            emb = torch.stack([torch.from_numpy(glove[w]) for w in word.split("_")]).mean(dim=0)
        else:
            emb = torch.from_numpy(glove[word])
        embeds.append(emb)
    return torch.stack(embeds)


def compute_cosine_similarity(names, weights: torch.Tensor) -> dict:
    normed = F.normalize(weights, dim=1)
    sim = (normed @ normed.t()).cpu().numpy()
    return {(names[i], names[j]): float(sim[i, j]) for i in range(len(names)) for j in range(len(names))}


def compute_feasibility(dataset: CompositionDataset, glove_path: str, device: torch.device) -> torch.Tensor:
    obj_sim = compute_cosine_similarity(dataset.objs, load_glove_embeddings(dataset.objs, glove_path).to(device))
    attr_sim = compute_cosine_similarity(dataset.attrs, load_glove_embeddings(dataset.attrs, glove_path).to(device))

    feasibility = dataset.seen_mask.clone().float()
    train_set = set(dataset.train_pairs)

    for a in dataset.attrs:
        for o in dataset.objs:
            if (a, o) in train_set:
                continue
            idx = dataset.pair2idx[(a, o)]
            score_obj = max(
                (obj_sim[(o, o2)] for o2 in dataset.objs if o2 != o and a in dataset.attrs_by_obj_train[o2]),
                default=-1.0,
            )
            score_attr = max(
                (attr_sim[(a, a2)] for a2 in dataset.attrs if a2 != a and o in dataset.obj_by_attrs_train[a2]),
                default=-1.0,
            )
            feasibility[idx] = 0.5 * (score_obj + score_attr)

    return feasibility * (1.0 - dataset.seen_mask.float())


def main():
    parser = argparse.ArgumentParser(description="Compute Open-World feasibility scores.")
    parser.add_argument("--dataset", type=str, required=True, choices=["mit-states", "ut-zappos", "cgqa"])
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--glove_path", type=str, default="data/glove.6B.300d.txt")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    dataset_path = args.dataset_path or os.path.join("data", args.dataset)
    output_path = args.output or os.path.join("data", f"feasibility_{args.dataset}.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CompositionDataset(dataset_path, phase="test", split="compositional-split-natural", open_world=True)
    feasibility = compute_feasibility(dataset, args.glove_path, device)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save({"feasibility": feasibility}, output_path)
    print(f"Saved feasibility tensor {tuple(feasibility.shape)} to {output_path}")


if __name__ == "__main__":
    main()
