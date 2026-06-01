import os
import os.path as osp
import numpy as np
import torch.utils.data as data
from PIL import Image


class Normalize(object):
    def __init__(self, mean=0.5, std=0.5):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        for k in sample.keys():
            if k in ["image", "image_semseg", "image_panseg"]:
                sample[k] = (sample[k] - self.mean) / self.std
        return sample


class MassRoad(data.Dataset):
    CATEGORY_NAMES = ["background", "road"]

    def __init__(
        self,
        data_root="dataset/massroad",
        split="train",
        transform=None,
        args_palette=None,
    ):
        print(f"Init MassRoad dataset, split={split}")

        self.data_root = data_root
        self.split = split
        self.transform = transform
        self.post_norm = Normalize()

        self.meta_data = {
            "category_names": self.CATEGORY_NAMES
        }

        self.img_dir = osp.join(data_root, "images")
        self.gt_dir = osp.join(data_root, "gt")

        if split == "train":
            list_path = osp.join(data_root, "metas", "train.txt")
        elif split == "val":
            list_path = osp.join(data_root, "metas", "val.txt")
        else:
            raise ValueError(f"Unknown split: {split}")

        self.ids = []
        with open(list_path, "r") as f:
            for line in f:
                name = line.strip()
                if name:
                    self.ids.append(name)

        print(f"MassRoad {split}: {len(self.ids)} samples")

    def find_file(self, folder, stem):
        for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
            path = osp.join(folder, stem + ext)
            if osp.exists(path):
                return path
        return None

    def mask_to_label(self, mask):
        arr = np.array(mask)

        if arr.ndim == 3:
            arr = arr[:, :, 0]

        if arr.max() <= 1:
            label = (arr > 0).astype(np.uint8)
        else:
            label = (arr > 127).astype(np.uint8)

        return label

    def label_to_rgb_semseg(self, label):
        """
        background = black
        road       = white
        """
        h, w = label.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[label == 1] = [255, 255, 255]
        return rgb

    def __getitem__(self, index):
        stem = self.ids[index]

        img_path = self.find_file(self.img_dir, stem)
        gt_path = self.find_file(self.gt_dir, stem)

        if img_path is None:
            raise FileNotFoundError(f"Image not found: {stem}")

        if gt_path is None:
            raise FileNotFoundError(f"GT not found: {stem}")

        image = Image.open(img_path).convert("RGB")
        gt_raw = Image.open(gt_path)

        gt_label = self.mask_to_label(gt_raw)
        image_semseg = self.label_to_rgb_semseg(gt_label)

        sample = {
            "image": image,
            "image_semseg": Image.fromarray(image_semseg),
            "gt_semseg": Image.fromarray(gt_label.astype(np.uint8)),
            "mask": Image.fromarray(np.ones_like(gt_label, dtype=np.uint8)),
            "text": "",
            "meta": {
                "image_file": img_path,
                "image_id": stem,
                "im_size": (image.size[1], image.size[0]),
            },
        }

        if self.transform is not None:
            sample = self.transform(sample)

        sample = self.post_norm(sample)

        return sample

    def __len__(self):
        return len(self.ids)