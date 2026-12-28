from itertools import product
import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    InterpolationMode,
    Normalize,
    RandomHorizontalFlip,
    RandomPerspective,
    RandomResizedCrop,
    RandomRotation,
    Resize,
    ToTensor,
)

BICUBIC = InterpolationMode.BICUBIC
IMAGE_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def transform_image(split: str = "train", imagenet: bool = False):
    if imagenet:
        return Compose(
            [
                RandomResizedCrop(IMAGE_SIZE),
                RandomHorizontalFlip(),
                ToTensor(),
                Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    if split in ("test", "val"):
        return Compose(
            [
                Resize(IMAGE_SIZE, interpolation=BICUBIC),
                CenterCrop(IMAGE_SIZE),
                lambda image: image.convert("RGB"),
                ToTensor(),
                Normalize(CLIP_MEAN, CLIP_STD),
            ]
        )

    return Compose(
        [
            Resize(IMAGE_SIZE, interpolation=BICUBIC),
            CenterCrop(IMAGE_SIZE),
            RandomHorizontalFlip(),
            RandomPerspective(),
            RandomRotation(degrees=5),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


class ImageLoader:
    def __init__(self, root: str):
        self.img_dir = root

    def __call__(self, img_rel_path: str) -> Image.Image:
        return Image.open(os.path.join(self.img_dir, img_rel_path)).convert("RGB")


class CompositionDataset(Dataset):
    """Standard Compositional Zero-Shot Learning dataset (MIT-States, UT-Zappos, C-GQA)."""

    def __init__(
        self,
        root: str,
        phase: str,
        split: str = "compositional-split-natural",
        open_world: bool = False,
        imagenet: bool = False,
        return_img: bool = False,
    ):
        self.root = root
        self.phase = phase
        self.split = split
        self.open_world = open_world
        self.return_img = return_img
        self.transform = transform_image(phase, imagenet=imagenet)
        self.loader = ImageLoader(os.path.join(self.root, "images"))

        (
            self.attrs,
            self.objs,
            self.pairs,
            self.train_pairs,
            self.val_pairs,
            self.test_pairs,
        ) = self.parse_split()

        if self.open_world:
            self.pairs = list(product(self.attrs, self.objs))

        self.train_data, self.val_data, self.test_data = self.get_split_info()
        if self.phase == "train":
            self.data = self.train_data
        elif self.phase == "val":
            self.data = self.val_data
        else:
            self.data = self.test_data

        self.obj2idx = {obj: idx for idx, obj in enumerate(self.objs)}
        self.attr2idx = {attr: idx for idx, attr in enumerate(self.attrs)}
        self.pair2idx = {pair: idx for idx, pair in enumerate(self.pairs)}
        self.train_pair_to_idx = {pair: idx for idx, pair in enumerate(self.train_pairs)}

        print(
            f"# train pairs: {len(self.train_pairs)} | # val pairs: {len(self.val_pairs)} | "
            f"# test pairs: {len(self.test_pairs)}"
        )
        print(
            f"# train images: {len(self.train_data)} | # val images: {len(self.val_data)} | "
            f"# test images: {len(self.test_data)}"
        )

        if self.open_world:
            seen_set = set(self.train_pairs)
            mask = [1 if pair in seen_set else 0 for pair in self.pairs]
            self.seen_mask = torch.BoolTensor(mask) * 1.0

            self.obj_by_attrs_train = {k: [] for k in self.attrs}
            self.attrs_by_obj_train = {k: [] for k in self.objs}
            for a, o in self.train_pairs:
                self.obj_by_attrs_train[a].append(o)
                self.attrs_by_obj_train[o].append(a)

    def get_split_info(self):
        meta_path = os.path.join(self.root, f"metadata_{self.split}.t7")
        data = torch.load(meta_path)
        valid_pairs = set(self.pairs)
        train_data, val_data, test_data = [], [], []
        for instance in data:
            image, attr, obj, settype = instance["image"], instance["attr"], instance["obj"], instance["set"]
            if attr == "NA" or (attr, obj) not in valid_pairs or settype == "NA":
                continue
            item = [image, attr, obj]
            if settype == "train":
                train_data.append(item)
            elif settype == "val":
                val_data.append(item)
            else:
                test_data.append(item)
        return train_data, val_data, test_data

    def parse_split(self):
        def parse_pairs(pair_file: str):
            with open(pair_file, "r", encoding="utf-8") as f:
                lines = f.read().strip().split("\n")
            pairs = [tuple(line.split()) for line in lines if line.strip()]
            attrs, objs = zip(*pairs)
            return attrs, objs, pairs

        split_dir = os.path.join(self.root, self.split)
        tr_attrs, tr_objs, tr_pairs = parse_pairs(os.path.join(split_dir, "train_pairs.txt"))
        vl_attrs, vl_objs, vl_pairs = parse_pairs(os.path.join(split_dir, "val_pairs.txt"))
        ts_attrs, ts_objs, ts_pairs = parse_pairs(os.path.join(split_dir, "test_pairs.txt"))

        all_attrs = sorted(set(tr_attrs + vl_attrs + ts_attrs))
        all_objs = sorted(set(tr_objs + vl_objs + ts_objs))
        all_pairs = sorted(set(tr_pairs + vl_pairs + ts_pairs))
        return all_attrs, all_objs, all_pairs, tr_pairs, vl_pairs, ts_pairs

    def __getitem__(self, index: int):
        image, attr, obj = self.data[index]
        img = self.transform(self.loader(image))
        pair_idx = self.train_pair_to_idx[(attr, obj)] if self.phase == "train" else self.pair2idx[(attr, obj)]
        if self.return_img:
            return [image, img, self.attr2idx[attr], self.obj2idx[obj], pair_idx]
        return [img, self.attr2idx[attr], self.obj2idx[obj], pair_idx]

    def __len__(self) -> int:
        return len(self.data)
