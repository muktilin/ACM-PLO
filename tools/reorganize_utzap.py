"""Reorganize UT-Zappos images into `<root>/images/<attr>_<obj>/` layout."""

import argparse
import os
import shutil

import torch
import tqdm


def main():
    parser = argparse.ArgumentParser(description="Reorganize UT-Zappos images into attr_obj folders.")
    parser.add_argument("--data_root", type=str, default="data/ut-zappos", help="Path to ut-zappos root directory")
    args = parser.parse_args()

    meta_path = os.path.join(args.data_root, "metadata_compositional-split-natural.t7")
    data = torch.load(meta_path)
    os.makedirs(os.path.join(args.data_root, "images"), exist_ok=True)

    for instance in tqdm.tqdm(data, desc="Reorganizing UT-Zappos"):
        image, attr, obj = instance["_image"], instance["attr"], instance["obj"]
        src_file = os.path.join(args.data_root, "_images", image)
        dst_dir = os.path.join(args.data_root, "images", f"{attr}_{obj}")
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(src_file, dst_dir)

    print(f"Done. Reorganized images under {os.path.join(args.data_root, 'images')}")


if __name__ == "__main__":
    main()
