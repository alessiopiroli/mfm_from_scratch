from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from mfm.utils.misc import (
    compute_fft,
    get_filenames,
    get_filepaths,
    get_highpass,
    get_lowpass,
    inverse_fft,
)


class VOCDataset(Dataset):
    def __init__(self, cfg, split="train"):
        self.cfg = cfg
        self.split = split
        self.root_dir = Path(self.cfg.DATA.root_dir)
        self.image_dir_07 = Path("VOC0712/VOC_dataset/VOCdevkit/VOC2007/JPEGImages")
        self.image_dir_12 = Path("VOC0712/VOC_dataset/VOCdevkit/VOC2012/JPEGImages")

        if self.split not in ["train", "val"]:
            raise ValueError(f"Please choose a correct split")

        if self.split == "train":
            self.filenames_07_file = Path.joinpath(
                self.root_dir,
                Path(
                    "VOC0712/VOC_dataset/VOCdevkit/VOC2007/ImageSets/Main/trainval.txt"
                ),
            )
            self.filenames_12_file = Path.joinpath(
                self.root_dir,
                Path(
                    "VOC0712/VOC_dataset/VOCdevkit/VOC2012/ImageSets/Main/trainval.txt"
                ),
            )

            self.filenames_07 = get_filenames(self.filenames_07_file)
            self.filenames_12 = get_filenames(self.filenames_12_file)

            self.filepaths_07 = get_filepaths(
                self.filenames_07, self.image_dir_07, self.root_dir
            )
            self.filepaths_12 = get_filepaths(
                self.filenames_12, self.image_dir_12, self.root_dir
            )

            self.filepaths = [*self.filepaths_07, *self.filepaths_12]
        else:
            self.filenames_file = Path.joinpath(
                self.root_dir,
                Path("VOC0712/VOC_dataset/VOCdevkit/VOC2007/ImageSets/Main/test.txt"),
            )
            self.filenames = get_filenames(self.filenames_file)
            self.filepaths = get_filepaths(
                self.filenames, self.image_dir_07, self.root_dir
            )

        rows, cols = self.cfg.ViT.img_size, self.cfg.ViT.img_size
        crow, ccol = rows // 2, cols // 2
        y, x = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        center_distances = torch.sqrt((x - ccol) ** 2 + (y - crow) ** 2)
        radius = float(self.cfg.TRANSFORM.radius)

        self.train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.RandomResizedCrop(
                    size=(self.cfg.ViT.img_size, self.cfg.ViT.img_size)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )

        self.val_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(size=(self.cfg.ViT.img_size, self.cfg.ViT.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )

        self.filter_spectrum = transforms.RandomChoice(
            [
                partial(get_lowpass, center_distances=center_distances, radius=radius),
                partial(get_highpass, center_distances=center_distances, radius=radius),
            ]
        )

        self.normalize = transforms.Compose(
            [
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                )
            ]
        )

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx, visualize=False):
        image_path = self.filepaths[idx]
        image = Image.open(image_path).convert("RGB")
        image = (
            self.train_transform(image)
            if self.split == "train"
            else self.val_transform(image)
        )
        image = self.normalize(image)
        spectrum = compute_fft(image)
        f_spectrum, mask = self.filter_spectrum(spectrum)
        f_image = inverse_fft(f_spectrum)

        return image, f_image, mask
