import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.unet import UNet
from datasets.lgg import LGGDataset
from datasets.cityscapes import CityscapesDataset


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset paths
LGG_DATA_DIR = PROJECT_ROOT / "data" / "lgg" / "kaggle_3m"
LGG_SPLIT_DIR = PROJECT_ROOT / "data" / "lgg" / "splits"

CITYSCAPES_DATA_DIR = PROJECT_ROOT / "data" / "cityscapes"

# Evaluation settings
BATCH_SIZE = 16
NUM_WORKERS = 0

IGNORE_LABEL = 255
NUM_CITYSCAPES_CLASSES = 19


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an original U-Net model."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["lgg", "cityscapes"],
        help="Dataset to use: lgg or cityscapes."
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the model checkpoint."
    )

    return parser.parse_args()


def get_device():
    """Select CUDA if available; otherwise use CPU."""
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def load_model(model_path, num_classes, device):
    """
    Load a trained U-Net model.

    Supports checkpoints saved as either:
      - A dictionary containing 'model_state_dict'
      - A raw state_dict
    """
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model = UNet(num_classes=num_classes)

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"Loaded model: {model_path}")

    return model


def create_lgg_dataloader():
    """Create the LGG test DataLoader."""
    test_csv = LGG_SPLIT_DIR / "test_data.csv"

    if not test_csv.exists():
        raise FileNotFoundError(
            f"LGG test CSV not found: {test_csv}\n"
            "Please generate the dataset splits first."
        )

    dataset = LGGDataset(
        csv_file=str(test_csv),
        data_dir=str(LGG_DATA_DIR)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print(f"LGG test images: {len(dataset)}")

    return loader


def create_cityscapes_dataloader():
    """Create the Cityscapes validation DataLoader."""
    dataset = CityscapesDataset(
        root_dir=str(CITYSCAPES_DATA_DIR),
        split="val",
        resize_size=(256, 256),
        max_samples=None
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Cityscapes validation images: {len(dataset)}")

    return loader


def evaluate_lgg(model, data_loader, device):
    """
    Evaluate LGG segmentation using tumor-region Dice.

    The foreground (tumor) class is class 1.
    Dice is calculated globally over all test pixels.
    """
    total_intersection = 0
    total_prediction = 0
    total_target = 0

    with torch.no_grad():
        for batch in data_loader:
            images, masks, mask_labels, *_ = batch

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            # Use the tumor channel (class 1).
            if masks.ndim == 4:
                targets = torch.argmax(masks, dim=1)
            else:
                targets = masks.long()

            predicted_tumor = predictions == 1
            target_tumor = targets == 1

            total_intersection += (
                predicted_tumor & target_tumor
            ).sum().item()

            total_prediction += predicted_tumor.sum().item()
            total_target += target_tumor.sum().item()

    denominator = total_prediction + total_target

    if denominator == 0:
        dice = 1.0
    else:
        dice = 2.0 * total_intersection / denominator

    return dice


def evaluate_cityscapes(model, data_loader, device):
    """
    Evaluate Cityscapes segmentation using per-class Dice.

    Pixels with label 255 are ignored.
    The final score is the mean Dice over classes present
    in the ground-truth validation data.
    """
    intersections = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64
    )

    prediction_counts = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64
    )

    target_counts = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64
    )

    with torch.no_grad():
        for batch in data_loader:
            images, masks, *_ = batch

            images = images.to(device)
            masks = masks.to(device).long()

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            valid_pixels = masks != IGNORE_LABEL

            for class_id in range(NUM_CITYSCAPES_CLASSES):
                predicted_class = (
                    (predictions == class_id) & valid_pixels
                )

                target_class = masks == class_id

                intersections[class_id] += (
                    predicted_class & target_class
                ).sum().item()

                prediction_counts[class_id] += (
                    predicted_class.sum().item()
                )

                target_counts[class_id] += (
                    target_class.sum().item()
                )

    dice_scores = {}

    for class_id in range(NUM_CITYSCAPES_CLASSES):
        # Exclude classes absent from the ground truth.
        if target_counts[class_id] == 0:
            continue

        denominator = (
            prediction_counts[class_id] + target_counts[class_id]
        )

        dice = (
            2.0 * intersections[class_id] / denominator
            if denominator > 0
            else 0.0
        )

        dice_scores[class_id] = dice.item()

    if not dice_scores:
        raise ValueError(
            "No valid classes were found in the validation dataset."
        )

    mean_dice = sum(dice_scores.values()) / len(dice_scores)

    return dice_scores, mean_dice


def main():
    args = parse_args()

    device = get_device()

    print("Dataset:", args.dataset)
    print("Device:", device)

    if args.dataset == "lgg":
        num_classes = 2
        data_loader = create_lgg_dataloader()

    else:
        num_classes = NUM_CITYSCAPES_CLASSES
        data_loader = create_cityscapes_dataloader()

    model = load_model(
        model_path=args.model,
        num_classes=num_classes,
        device=device
    )

    print("\nStarting evaluation...")

    if args.dataset == "lgg":
        dice = evaluate_lgg(
            model=model,
            data_loader=data_loader,
            device=device
        )

        print("\n===== LGG Evaluation =====")
        print(f"Tumor Dice: {dice:.6f}")

    else:
        dice_scores, mean_dice = evaluate_cityscapes(
            model=model,
            data_loader=data_loader,
            device=device
        )

        print("\n===== Cityscapes Evaluation =====")

        for class_id, dice in dice_scores.items():
            print(f"Class {class_id:2d}: Dice = {dice:.6f}")

        print("---------------------------")
        print(f"Mean Dice: {mean_dice:.6f}")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
