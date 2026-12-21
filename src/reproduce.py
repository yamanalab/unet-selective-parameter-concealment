import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.unet import UNet
from datasets.lgg import (
    LGGDataset,
    CSV_COLUMN,
    MASK_SUFFIX,
    ORIGINAL_TUMOR_POSITIVE,
    ORIGINAL_TUMOR_NEGATIVE,
)
from datasets.cityscapes import (
    CityscapesDataset,
    get_cityscapes_pairs,
)
from utils.reproduce import load_checkpoint, reproduce_model
from utils.train import BATCH_SIZE


# ============================================================
# Paths and fixed sampling settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LGG_DATA_DIR = PROJECT_ROOT / "data" / "lgg" / "kaggle_3m"
LGG_SPLIT_DIR = PROJECT_ROOT / "data" / "lgg" / "splits"
CITYSCAPES_DATA_DIR = PROJECT_ROOT / "data" / "cityscapes"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Sampling order is deliberately independent of --seed.
DATA_SAMPLING_SEED = 42


# ============================================================
# Randomness
# ============================================================

def set_training_seed(seed):
    """Fix model initialization, DataLoader shuffling, and training RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Training seed: {seed}")


def make_generator(seed):
    """Create a DataLoader generator; None leaves it unseeded."""
    if seed is None:
        return None

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


# ============================================================
# Data selection
# ============================================================

def validate_data_size(data_size, available_size):
    if data_size is None:
        return available_size

    if data_size <= 0:
        raise ValueError("--data-size must be a positive integer.")

    if data_size > available_size:
        raise ValueError(
            f"--data-size ({data_size}) exceeds the number of "
            f"available training images ({available_size})."
        )

    return data_size


def load_lgg_training_csv():
    """Ensure the original train/test split exists and read original train CSV."""
    original_csv = LGG_SPLIT_DIR / "original_data.csv"
    test_csv = LGG_SPLIT_DIR / "test_data.csv"

    if not original_csv.exists() or not test_csv.exists():
        from datasets.lgg import create_splits

        print("LGG split CSV files were not found. Creating splits...")
        LGG_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        # Keep the established original/test partition deterministic.
        create_splits(
            data_dir=str(LGG_DATA_DIR),
            output_dir=str(LGG_SPLIT_DIR),
            seed=DATA_SAMPLING_SEED,
        )

    import pandas as pd

    frame = pd.read_csv(original_csv)
    if CSV_COLUMN not in frame.columns:
        raise ValueError(
            f"'{original_csv}' must contain the '{CSV_COLUMN}' column."
        )
    if frame[CSV_COLUMN].isna().any():
        raise ValueError(f"'{original_csv}' contains empty file entries.")

    files = frame[CSV_COLUMN].astype(str).tolist()
    if len(files) != ORIGINAL_TUMOR_POSITIVE + ORIGINAL_TUMOR_NEGATIVE:
        raise ValueError(
            "Unexpected number of original LGG training images: "
            f"{len(files)}."
        )

    return files


def get_lgg_classification(file_name):
    """Return True for tumor-positive and False for tumor-negative."""
    mask_path = LGG_DATA_DIR / f"{file_name}{MASK_SUFFIX}"

    if not mask_path.exists():
        raise FileNotFoundError(f"LGG mask not found: {mask_path}")

    from PIL import Image

    with Image.open(mask_path) as mask:
        return bool(np.asarray(mask).max() > 0)


def select_lgg_training_files(files, data_size):
    """
    Select a class-proportional LGG subset with nested prefixes.

    Tumor-positive and tumor-negative entries are independently shuffled
    once using DATA_SAMPLING_SEED. For every requested size, each class
    contributes a prefix of its fixed ordering. Consequently, increasing
    --data-size never removes an image selected at a smaller size.
    """
    positive = []
    negative = []

    for file_name in files:
        if get_lgg_classification(file_name):
            positive.append(file_name)
        else:
            negative.append(file_name)

    if len(positive) != ORIGINAL_TUMOR_POSITIVE:
        raise ValueError(
            "Unexpected number of tumor-positive images in original_data.csv: "
            f"expected {ORIGINAL_TUMOR_POSITIVE}, found {len(positive)}."
        )
    if len(negative) != ORIGINAL_TUMOR_NEGATIVE:
        raise ValueError(
            "Unexpected number of tumor-negative images in original_data.csv: "
            f"expected {ORIGINAL_TUMOR_NEGATIVE}, found {len(negative)}."
        )

    rng = np.random.default_rng(DATA_SAMPLING_SEED)
    positive_order = rng.permutation(positive).tolist()
    negative_order = rng.permutation(negative).tolist()

    total_size = validate_data_size(
        data_size,
        len(positive_order) + len(negative_order),
    )

    # Round to the nearest integer; the negative count is the remainder.
    positive_count = int(
        np.floor(
            total_size
            * len(positive_order)
            / (len(positive_order) + len(negative_order))
            + 0.5
        )
    )
    negative_count = total_size - positive_count

    if positive_count > len(positive_order) or negative_count > len(negative_order):
        raise ValueError("Requested LGG class allocation exceeds availability.")

    selected = (
        positive_order[:positive_count]
        + negative_order[:negative_count]
    )

    # Keep DataLoader order independent of the class grouping while retaining
    # the nested-set property of the selected samples.
    selected_rng = np.random.default_rng(DATA_SAMPLING_SEED)
    selected = selected_rng.permutation(selected).tolist()

    print(
        "LGG subset: "
        f"{len(selected)} images "
        f"(tumor-positive: {positive_count}, "
        f"tumor-negative: {negative_count})"
    )

    return selected


def create_lgg_dataloader(data_size=None, training_seed=None):
    files = load_lgg_training_csv()
    selected_files = select_lgg_training_files(files, data_size)

    # Build a temporary in-memory subset CSV-free by filtering the Dataset's
    # file list after initialization. The underlying Dataset remains unchanged.
    dataset = LGGDataset(
        csv_file=str(LGG_SPLIT_DIR / "original_data.csv"),
        data_dir=str(LGG_DATA_DIR),
    )

    file_to_index = {name: index for index, name in enumerate(dataset.files)}
    indices = [file_to_index[name] for name in selected_files]
    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=make_generator(training_seed),
    )

    print("LGG reproduction training images:", len(subset))
    return loader


def create_cityscapes_dataloader(data_size=None, training_seed=None):
    """
    Select a nested random subset of Cityscapes train images.

    The full filename-matched image/mask pair list is shuffled once with
    DATA_SAMPLING_SEED, then the first N pairs are used.
    """
    pairs = get_cityscapes_pairs(
        root_dir=str(CITYSCAPES_DATA_DIR),
        split="train",
    )

    rng = np.random.default_rng(DATA_SAMPLING_SEED)
    shuffled_indices = rng.permutation(len(pairs)).tolist()

    total_size = validate_data_size(data_size, len(pairs))
    selected_pairs = [pairs[index] for index in shuffled_indices[:total_size]]

    # CityscapesDataset discovers pairs itself. Supplying an explicit subset
    # through its pairs field avoids a second independent random selection.
    dataset = CityscapesDataset(
        root_dir=str(CITYSCAPES_DATA_DIR),
        split="train",
        resize_size=(256, 256),
        max_samples=None,
    )
    pair_to_index = {
        (str(image_path), str(mask_path)): index
        for index, (image_path, mask_path) in enumerate(dataset.pairs)
    }
    indices = [
        pair_to_index[(str(image_path), str(mask_path))]
        for image_path, mask_path in selected_pairs
    ]
    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=make_generator(training_seed),
    )

    print("Cityscapes reproduction training images:", len(subset))
    return loader


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce a U-Net using selected hidden blocks."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["lgg", "cityscapes"],
        help="Dataset used for reproduction training.",
    )
    parser.add_argument(
        "--original-model",
        required=True,
        type=str,
        help="Path to the original model checkpoint.",
    )
    parser.add_argument(
        "--hidden-blocks",
        required=True,
        nargs="+",
        type=int,
        choices=range(1, 10),
        metavar="BLOCK",
        help="One or more hidden block numbers (1-9).",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Freeze copied modules. Hidden modules remain trainable.",
    )
    parser.add_argument(
        "--data-size",
        type=int,
        default=None,
        help="Number of training images. Uses all training images if omitted.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=str,
        help="Output checkpoint path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Training seed for initialization, DataLoader shuffling, and training.",
    )

    return parser.parse_args()


def resolve_project_path(path):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def main():
    args = parse_args()

    if args.data_size is not None and args.data_size <= 0:
        raise ValueError("--data-size must be a positive integer.")

    # Sampling order always uses seed 42. This optional seed controls
    # model initialization, DataLoader shuffling, and training randomness.
    if args.seed is not None:
        set_training_seed(args.seed)

    if args.dataset == "lgg":
        num_classes = 2
        train_loader = create_lgg_dataloader(
            data_size=args.data_size,
            training_seed=args.seed,
        )
    else:
        num_classes = 19
        train_loader = create_cityscapes_dataloader(
            data_size=args.data_size,
            training_seed=args.seed,
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    original_checkpoint = resolve_project_path(args.original_model)
    output_path = resolve_project_path(args.output)

    # The same architecture and output dimensions are used for both models.
    original_model = UNet(num_classes=num_classes)
    load_checkpoint(
        model=original_model,
        checkpoint_path=original_checkpoint,
        device=device,
    )
    original_model.eval()

    # Initialize hidden modules only after the optional training seed is set.
    reproduced_model = UNet(num_classes=num_classes)

    hidden_blocks = list(dict.fromkeys(args.hidden_blocks))

    print("\n===== Reproduction Run =====")
    print("Dataset:", args.dataset)
    print("Original model:", original_checkpoint)
    print("Hidden blocks:", hidden_blocks)
    print("Freeze copied modules:", args.freeze)
    print("Data size:", len(train_loader.dataset))
    print("Data sampling seed:", DATA_SAMPLING_SEED)
    print("Training seed:", args.seed)
    print("Output:", output_path)
    print("Device:", device)
    print("============================\n")

    reproduce_model(
        original_model=original_model,
        reproduced_model=reproduced_model,
        train_loader=train_loader,
        dataset_name=args.dataset,
        hidden_blocks=hidden_blocks,
        output_path=output_path,
        freeze=args.freeze,
        device=device,
    )


if __name__ == "__main__":
    main()
