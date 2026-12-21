from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


# ============================================================
# Constants
# ============================================================

NUM_CLASSES = 19
IGNORE_LABEL = 255

IMAGE_DIR_NAME = "leftImg8bit"
MASK_DIR_NAME = "gtFine"

RESIZE_SIZE = (256, 256)  # (height, width)

# Cityscapes labelIds -> trainIds
ID_TO_TRAIN_ID = {
    0: IGNORE_LABEL,
    1: IGNORE_LABEL,
    2: IGNORE_LABEL,
    3: IGNORE_LABEL,
    4: IGNORE_LABEL,
    5: IGNORE_LABEL,
    6: IGNORE_LABEL,
    7: 0,
    8: 1,
    9: IGNORE_LABEL,
    10: IGNORE_LABEL,
    11: 2,
    12: 3,
    13: 4,
    14: IGNORE_LABEL,
    15: IGNORE_LABEL,
    16: IGNORE_LABEL,
    17: 5,
    18: IGNORE_LABEL,
    19: 6,
    20: 7,
    21: 8,
    22: 9,
    23: 10,
    24: 11,
    25: 12,
    26: 13,
    27: 14,
    28: 15,
    29: IGNORE_LABEL,
    30: IGNORE_LABEL,
    31: 16,
    32: 17,
    33: 18,
}


# ============================================================
# Label conversion
# ============================================================

def remap_mask(mask):
    """
    Convert Cityscapes labelIds to trainIds.

    Args:
        mask (np.ndarray): Original labelIds mask.

    Returns:
        np.ndarray: trainIds mask (int64).
    """
    lut = np.full(256, IGNORE_LABEL, dtype=np.uint8)

    for label_id, train_id in ID_TO_TRAIN_ID.items():
        lut[label_id] = train_id

    # 255 (void) and other unmapped values become IGNORE_LABEL.
    mask = np.asarray(mask, dtype=np.uint8)
    return lut[mask].astype(np.int64)


# ============================================================
# File matching
# ============================================================

def get_cityscapes_pairs(root_dir, split):
    """
    Find and pair Cityscapes images and masks by filename.

    Expected directory structure:

        root_dir/
            leftImg8bit/
                train/
                    city/
                        *_leftImg8bit.png
                val/
                    city/
                        *_leftImg8bit.png
            gtFine/
                train/
                    city/
                        *_gtFine_labelIds.png
                val/
                    city/
                        *_gtFine_labelIds.png
    """
    root_dir = Path(root_dir)

    if split not in ("train", "val"):
        raise ValueError(
            f"split must be 'train' or 'val', but got '{split}'."
        )

    image_root = root_dir / IMAGE_DIR_NAME / split
    mask_root = root_dir / MASK_DIR_NAME / split

    if not image_root.exists():
        raise FileNotFoundError(
            f"Image directory not found: {image_root}"
        )

    if not mask_root.exists():
        raise FileNotFoundError(
            f"Mask directory not found: {mask_root}"
        )

    image_files = sorted(image_root.rglob("*_leftImg8bit.png"))
    mask_files = sorted(mask_root.rglob("*_gtFine_labelIds.png"))

    # Create dictionaries using the filename without suffix.
    image_dict = {
        path.name.removesuffix("_leftImg8bit.png"): path
        for path in image_files
    }

    mask_dict = {
        path.name.removesuffix("_gtFine_labelIds.png"): path
        for path in mask_files
    }

    image_keys = set(image_dict)
    mask_keys = set(mask_dict)

    missing_masks = image_keys - mask_keys
    missing_images = mask_keys - image_keys

    if missing_masks or missing_images:
        raise ValueError(
            "Image-mask pairing failed.\n"
            f"Images without masks: {len(missing_masks)}\n"
            f"Masks without images: {len(missing_images)}"
        )

    if not image_dict:
        raise RuntimeError(
            f"No Cityscapes images found in: {image_root}"
        )

    pairs = [
        (image_dict[key], mask_dict[key])
        for key in sorted(image_keys)
    ]

    return pairs


# ============================================================
# Dataset
# ============================================================

class CityscapesDataset(Dataset):
    """
    Cityscapes dataset for semantic segmentation.

    Args:
        root_dir (str or Path):
            Cityscapes dataset root directory.
        split (str):
            'train' or 'val'.
        resize_size (tuple):
            Image and mask size (height, width).
        max_samples (int or None):
            Maximum number of samples to use.
            None means use all samples.
        seed (int or None):
            Random seed for sample selection.
            None means no fixed seed.
    """

    def __init__(
        self,
        root_dir="data/cityscapes",
        split="train",
        resize_size=RESIZE_SIZE,
        max_samples=None,
        seed=None,
    ):
        self.resize_size = resize_size

        self.pairs = get_cityscapes_pairs(
            root_dir=root_dir,
            split=split,
        )

        # Select a subset when max_samples is specified.
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive.")

            if max_samples > len(self.pairs):
                raise ValueError(
                    f"Requested {max_samples} samples, "
                    f"but only {len(self.pairs)} are available."
                )

            if seed is None:
                indices = random.sample(
                    range(len(self.pairs)),
                    max_samples,
                )
            else:
                rng = random.Random(seed)
                indices = rng.sample(
                    range(len(self.pairs)),
                    max_samples,
                )

            self.pairs = [self.pairs[i] for i in indices]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]

        # Load image and mask.
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        # Resize image using bilinear interpolation.
        image = TF.resize(
            image,
            self.resize_size,
            interpolation=InterpolationMode.BILINEAR,
        )

        # Resize mask using nearest-neighbor interpolation.
        mask = TF.resize(
            mask,
            self.resize_size,
            interpolation=InterpolationMode.NEAREST,
        )

        # Convert image to float32 tensor and normalize to [0, 1].
        image = np.asarray(image, dtype=np.float32)
        image = image.transpose(2, 0, 1) / 255.0
        image = torch.from_numpy(image)

        # Convert labelIds to trainIds.
        mask = np.asarray(mask)
        mask = remap_mask(mask)
        mask = torch.from_numpy(mask)

        return image, mask, str(image_path), str(mask_path)
