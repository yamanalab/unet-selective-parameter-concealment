import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


# LGG dataset split settings
TOTAL_IMAGES = 3929

ORIGINAL_TUMOR_POSITIVE = 1098
ORIGINAL_TUMOR_NEGATIVE = 2045

TEST_TUMOR_POSITIVE = 275
TEST_TUMOR_NEGATIVE = 511

CSV_COLUMN = "File"
MASK_SUFFIX = "_mask.tif"

# Default image size (height, width)
IMAGE_SIZE = (256, 256)


class LGGDataset(Dataset):
    """
    PyTorch Dataset for the LGG MRI segmentation dataset.

    Each CSV file must contain a column named "File".
    The entries are relative image paths without extensions.

    Returns:
        image:
            FloatTensor of shape [3, H, W], values in [0, 1].

        mask:
            FloatTensor of shape [2, H, W], one-hot encoded mask.
            Channel 0: background
            Channel 1: tumor

        mask_label:
            LongTensor of shape [H, W].
            Background = 0, tumor = 1.

        image_path:
            Absolute path to the original image.

        mask_path:
            Absolute path to the corresponding mask.
    """

    def __init__(
        self,
        csv_file,
        data_dir,
        image_size=IMAGE_SIZE
    ):
        self.csv_file = Path(csv_file)
        self.data_dir = Path(data_dir)
        self.image_size = image_size

        if not self.csv_file.exists():
            raise FileNotFoundError(
                f"CSV file not found: {self.csv_file}"
            )

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.data_dir}"
            )

        self.data = pd.read_csv(self.csv_file)

        if CSV_COLUMN not in self.data.columns:
            raise ValueError(
                f"CSV must contain a '{CSV_COLUMN}' column: "
                f"{self.csv_file}"
            )

        if self.data[CSV_COLUMN].isna().any():
            raise ValueError(
                f"CSV contains empty entries in '{CSV_COLUMN}': "
                f"{self.csv_file}"
            )

        self.files = self.data[CSV_COLUMN].astype(str).tolist()

        if not self.files:
            raise ValueError(
                f"No image entries found in: {self.csv_file}"
            )

        # Check that all corresponding image and mask files exist.
        for file_name in self.files:
            image_path, mask_path = self._get_paths(file_name)

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Image file not found: {image_path}"
                )

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Mask file not found: {mask_path}"
                )

    def __len__(self):
        return len(self.files)

    def _get_paths(self, file_name):
        """
        Construct image and mask paths from a CSV entry.
        """
        image_path = self.data_dir / f"{file_name}.tif"
        mask_path = self.data_dir / f"{file_name}{MASK_SUFFIX}"

        return image_path, mask_path

    def __getitem__(self, index):
        file_name = self.files[index]
        image_path, mask_path = self._get_paths(file_name)

        # Load the MRI image.
        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.image_size is not None:
                image = image.resize(
                    (self.image_size[1], self.image_size[0]),
                    Image.Resampling.BILINEAR
                )

            image_array = np.array(
                image,
                dtype=np.float32
            ) / 255.0

        # Convert image from HWC to CHW.
        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        # Load the segmentation mask.
        with Image.open(mask_path) as mask:
            mask = mask.convert("L")

            if self.image_size is not None:
                mask = mask.resize(
                    (self.image_size[1], self.image_size[0]),
                    Image.Resampling.NEAREST
                )

            mask_array = np.array(mask)

        # Convert the mask into binary labels.
        # 0 = background, 1 = tumor.
        mask_label = torch.from_numpy(
            (mask_array > 0).astype(np.int64)
        )

        # Convert the binary mask into one-hot representation.
        # Shape: [2, H, W]
        mask_tensor = torch.stack(
            [
                (mask_label == 0),
                (mask_label == 1)
            ],
            dim=0
        ).float()

        return (
            image_tensor,
            mask_tensor,
            mask_label,
            str(image_path),
            str(mask_path)
        )


def classify_images(data_dir):
    """
    Classify LGG images into tumor-positive and tumor-negative groups.

    A mask whose maximum pixel value is 0 is classified as
    tumor-negative. Otherwise, it is classified as tumor-positive.

    Returns:
        tumor_positive: List of image paths without extensions.
        tumor_negative: List of image paths without extensions.
    """
    data_dir = Path(data_dir)

    tumor_positive = []
    tumor_negative = []

    mask_paths = sorted(data_dir.rglob(f"*{MASK_SUFFIX}"))

    if not mask_paths:
        raise FileNotFoundError(
            f"No mask files found in: {data_dir}"
        )

    for mask_path in mask_paths:
        image_path = Path(
            str(mask_path).replace(MASK_SUFFIX, ".tif")
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Corresponding image not found: {image_path}"
            )

        with Image.open(mask_path) as mask:
            mask_array = np.array(mask)

        # Store paths relative to the dataset root, without extensions.
        relative_path = image_path.relative_to(data_dir)
        file_name = str(relative_path.with_suffix(""))

        if np.max(mask_array) == 0:
            tumor_negative.append(file_name)
        else:
            tumor_positive.append(file_name)

    return tumor_positive, tumor_negative


def split_class(files, test_size, rng):
    """
    Randomly split one class into training and test datasets.
    """
    files = np.asarray(files, dtype=object)
    files = rng.permutation(files)

    if test_size > len(files):
        raise ValueError(
            f"Requested test size ({test_size}) exceeds "
            f"the number of available images ({len(files)})."
        )

    test_files = files[:test_size].tolist()
    train_files = files[test_size:].tolist()

    return train_files, test_files


def create_splits(data_dir, output_dir, seed=None):
    """
    Create the original training dataset and the test dataset.

    The split sizes are fixed to match the experimental settings.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    rng = np.random.default_rng(seed)

    tumor_positive, tumor_negative = classify_images(data_dir)

    print(f"Tumor-positive images: {len(tumor_positive)}")
    print(f"Tumor-negative images: {len(tumor_negative)}")
    print(f"Total images: {len(tumor_positive) + len(tumor_negative)}")

    # Check the total number of images.
    if len(tumor_positive) + len(tumor_negative) != TOTAL_IMAGES:
        raise ValueError(
            "Unexpected number of images. "
            f"Expected {TOTAL_IMAGES}, but found "
            f"{len(tumor_positive) + len(tumor_negative)}."
        )

    # Split tumor-positive images.
    positive_train, positive_test = split_class(
        tumor_positive,
        TEST_TUMOR_POSITIVE,
        rng
    )

    # Split tumor-negative images.
    negative_train, negative_test = split_class(
        tumor_negative,
        TEST_TUMOR_NEGATIVE,
        rng
    )

    # Check the resulting training dataset sizes.
    if len(positive_train) != ORIGINAL_TUMOR_POSITIVE:
        raise ValueError(
            "Unexpected number of tumor-positive training images."
        )

    if len(negative_train) != ORIGINAL_TUMOR_NEGATIVE:
        raise ValueError(
            "Unexpected number of tumor-negative training images."
        )

    # Combine and shuffle each dataset.
    original_files = rng.permutation(
        positive_train + negative_train
    ).tolist()

    test_files = rng.permutation(
        positive_test + negative_test
    ).tolist()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV files.
    pd.DataFrame({CSV_COLUMN: original_files}).to_csv(
        output_dir / "original_data.csv",
        index=False
    )

    pd.DataFrame({CSV_COLUMN: test_files}).to_csv(
        output_dir / "test_data.csv",
        index=False
    )

    print("\nDataset split completed.")
    print(
        f"Original: {len(original_files)} "
        f"(positive: {len(positive_train)}, "
        f"negative: {len(negative_train)})"
    )
    print(
        f"Test: {len(test_files)} "
        f"(positive: {len(positive_test)}, "
        f"negative: {len(negative_test)})"
    )
    print(f"CSV files saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Create LGG dataset splits."
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/lgg/kaggle_3m",
        help="Path to the LGG dataset directory."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/lgg/splits",
        help="Directory to save the split CSV files."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. If omitted, the split is not fixed."
    )

    args = parser.parse_args()

    create_splits(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
