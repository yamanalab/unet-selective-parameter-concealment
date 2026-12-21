import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.unet import UNet
from datasets.lgg import create_splits, LGGDataset
from datasets.cityscapes import CityscapesDataset
from utils.train import train_model, BATCH_SIZE


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset paths
LGG_DATA_DIR = PROJECT_ROOT / "data" / "lgg" / "kaggle_3m"
LGG_SPLIT_DIR = PROJECT_ROOT / "data" / "lgg" / "splits"

CITYSCAPES_DATA_DIR = PROJECT_ROOT / "data" / "cityscapes"

# Default output directory
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def set_seed(seed):
    """
    Fix random seeds for reproducibility.
    This function is called only when a seed is specified.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("Random seed:", seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an original U-Net model."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["lgg", "cityscapes"],
        help="Dataset to use: lgg or cityscapes."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output checkpoint path."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. If omitted, random seeds are not fixed."
    )

    return parser.parse_args()


def create_lgg_dataloader(seed=None):
    """
    Create the LGG training DataLoader.

    All images listed in original_data.csv are used.
    If the split CSV files do not exist, they are generated.
    """
    original_csv = LGG_SPLIT_DIR / "original_data.csv"
    test_csv = LGG_SPLIT_DIR / "test_data.csv"

    # Generate split CSV files if necessary.
    if not original_csv.exists() or not test_csv.exists():
        print("LGG split CSV files were not found.")
        print("Generating dataset splits...")

        LGG_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

        create_splits(
            data_dir=str(LGG_DATA_DIR),
            output_dir=str(LGG_SPLIT_DIR),
            seed=seed
        )

    # Load all original training data.
    dataset = LGGDataset(
        csv_file=str(original_csv),
        data_dir=str(LGG_DATA_DIR)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print("LGG training images:", len(dataset))

    return loader


def create_cityscapes_dataloader():
    """
    Create the Cityscapes training DataLoader.

    All images in the train split are used.
    """
    dataset = CityscapesDataset(
        root_dir=str(CITYSCAPES_DATA_DIR),
        split="train",
        resize_size=(256, 256),
        max_samples=None
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print("Cityscapes training images:", len(dataset))

    return loader


def main():
    args = parse_args()

    # Fix random seeds only when explicitly requested.
    if args.seed is not None:
        set_seed(args.seed)

    # Select dataset and model configuration.
    if args.dataset == "lgg":
        print("Dataset: LGG")

        train_loader = create_lgg_dataloader(seed=args.seed)
        model = UNet(num_classes=2)

        default_output = OUTPUT_DIR / "lgg_original.pth"

    elif args.dataset == "cityscapes":
        print("Dataset: Cityscapes")

        train_loader = create_cityscapes_dataloader()
        model = UNet(num_classes=19)

        default_output = OUTPUT_DIR / "cityscapes_original.pth"

    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))

    # Determine checkpoint output path.
    output_path = (
        Path(args.output)
        if args.output is not None
        else default_output
    )

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Batch size:", BATCH_SIZE)
    print("Output:", output_path)

    # Start training.
    train_model(
        model=model,
        train_loader=train_loader,
        dataset_name=args.dataset,
        output_path=str(output_path)
    )


if __name__ == "__main__":
    main()
