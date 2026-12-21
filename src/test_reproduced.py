import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.unet import UNet
from datasets.lgg import LGGDataset
from datasets.cityscapes import CityscapesDataset


# ============================================================
# Paths and evaluation settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LGG_DATA_DIR = PROJECT_ROOT / "data" / "lgg" / "kaggle_3m"
LGG_SPLIT_DIR = PROJECT_ROOT / "data" / "lgg" / "splits"
CITYSCAPES_DATA_DIR = PROJECT_ROOT / "data" / "cityscapes"

BATCH_SIZE = 16
NUM_WORKERS = 0

NUM_CITYSCAPES_CLASSES = 19
IGNORE_LABEL = 255


# ============================================================
# Arguments and model loading
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a reproduced U-Net model against the ground truth "
            "and the original model's predictions."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["lgg", "cityscapes"],
        help="Dataset to use: lgg or cityscapes.",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the reproduced model checkpoint.",
    )

    parser.add_argument(
        "--original-model",
        type=str,
        required=True,
        help="Path to the original model checkpoint.",
    )

    return parser.parse_args()


def get_device():
    """Select CUDA if available; otherwise use CPU."""
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def resolve_project_path(path):
    """Resolve relative paths from the public_code directory."""
    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def load_model(model_path, num_classes, device):
    """
    Load a trained U-Net model.

    Supports checkpoints saved as either:
      - A dictionary containing 'model_state_dict'
      - A raw state_dict
    """
    model_path = resolve_project_path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model = UNet(num_classes=num_classes)

    checkpoint = torch.load(
        model_path,
        map_location=device,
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


# ============================================================
# DataLoaders
# ============================================================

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
        data_dir=str(LGG_DATA_DIR),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"LGG test images: {len(dataset)}")

    return loader


def create_cityscapes_dataloader():
    """Create the Cityscapes validation DataLoader."""
    dataset = CityscapesDataset(
        root_dir=str(CITYSCAPES_DATA_DIR),
        split="val",
        resize_size=(256, 256),
        max_samples=None,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Cityscapes validation images: {len(dataset)}")

    return loader


# ============================================================
# Dice calculations
# ============================================================

def binary_dice(intersection, prediction_count, target_count):
    """Calculate Dice from globally accumulated pixel counts."""
    denominator = prediction_count + target_count

    if denominator == 0:
        return 1.0

    return 2.0 * intersection / denominator


def evaluate_lgg(reproduced_model, original_model, data_loader, device):
    """
    Evaluate LGG using tumor-region Dice.

    dsc_gt:
        Reproduced prediction vs. ground-truth tumor mask.

    dsc_target:
        Reproduced prediction vs. original-model tumor prediction.

    Both scores are calculated globally over all test pixels.
    """
    gt_intersection = 0
    gt_prediction_count = 0
    gt_target_count = 0

    target_intersection = 0
    target_reproduced_count = 0
    target_original_count = 0

    with torch.no_grad():
        for batch in data_loader:
            images, _, mask_labels, *_ = batch

            images = images.to(device)
            mask_labels = mask_labels.to(device).long()

            reproduced_outputs = reproduced_model(images)
            original_outputs = original_model(images)

            reproduced_predictions = torch.argmax(
                reproduced_outputs,
                dim=1,
            )
            original_predictions = torch.argmax(
                original_outputs,
                dim=1,
            )

            reproduced_tumor = reproduced_predictions == 1
            ground_truth_tumor = mask_labels == 1
            original_tumor = original_predictions == 1

            gt_intersection += (
                reproduced_tumor & ground_truth_tumor
            ).sum().item()
            gt_prediction_count += reproduced_tumor.sum().item()
            gt_target_count += ground_truth_tumor.sum().item()

            target_intersection += (
                reproduced_tumor & original_tumor
            ).sum().item()
            target_reproduced_count += reproduced_tumor.sum().item()
            target_original_count += original_tumor.sum().item()

    dsc_gt = binary_dice(
        gt_intersection,
        gt_prediction_count,
        gt_target_count,
    )

    dsc_target = binary_dice(
        target_intersection,
        target_reproduced_count,
        target_original_count,
    )

    return dsc_gt, dsc_target


def evaluate_cityscapes(
    reproduced_model,
    original_model,
    data_loader,
    device,
):
    """
    Evaluate Cityscapes using mean per-class Dice.

    dsc_gt:
        Mean Dice over classes present in the ground-truth validation masks.

    dsc_target:
        Mean Dice over classes predicted by the original model on valid
        ground-truth pixels.

    Ground-truth pixels with label 255 are excluded from both calculations.
    """
    gt_intersections = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64,
    )
    gt_reproduced_counts = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64,
    )
    gt_target_counts = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64,
    )

    target_intersections = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64,
    )
    target_reproduced_counts = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64,
    )
    target_original_counts = torch.zeros(
        NUM_CITYSCAPES_CLASSES,
        dtype=torch.float64,
    )

    with torch.no_grad():
        for batch in data_loader:
            images, masks, *_ = batch

            images = images.to(device)
            masks = masks.to(device).long()

            reproduced_outputs = reproduced_model(images)
            original_outputs = original_model(images)

            reproduced_predictions = torch.argmax(
                reproduced_outputs,
                dim=1,
            )
            original_predictions = torch.argmax(
                original_outputs,
                dim=1,
            )

            valid_pixels = masks != IGNORE_LABEL

            for class_id in range(NUM_CITYSCAPES_CLASSES):
                reproduced_class = (
                    (reproduced_predictions == class_id) & valid_pixels
                )
                ground_truth_class = masks == class_id
                original_class = (
                    (original_predictions == class_id) & valid_pixels
                )

                # Reproduced prediction vs. ground truth.
                gt_intersections[class_id] += (
                    reproduced_class & ground_truth_class
                ).sum().item()
                gt_reproduced_counts[class_id] += (
                    reproduced_class.sum().item()
                )
                gt_target_counts[class_id] += (
                    ground_truth_class.sum().item()
                )

                # Reproduced prediction vs. original prediction.
                target_intersections[class_id] += (
                    reproduced_class & original_class
                ).sum().item()
                target_reproduced_counts[class_id] += (
                    reproduced_class.sum().item()
                )
                target_original_counts[class_id] += (
                    original_class.sum().item()
                )

    gt_scores = []
    target_scores = []

    for class_id in range(NUM_CITYSCAPES_CLASSES):
        # dsc_gt: include classes present in the ground truth.
        if gt_target_counts[class_id] > 0:
            denominator = (
                gt_reproduced_counts[class_id]
                + gt_target_counts[class_id]
            )
            score = (
                2.0 * gt_intersections[class_id] / denominator
                if denominator > 0
                else 0.0
            )
            gt_scores.append(score.item())

        # dsc_target: include classes predicted by the original model
        # on pixels whose ground-truth label is not ignored.
        if target_original_counts[class_id] > 0:
            denominator = (
                target_reproduced_counts[class_id]
                + target_original_counts[class_id]
            )
            score = (
                2.0 * target_intersections[class_id] / denominator
                if denominator > 0
                else 0.0
            )
            target_scores.append(score.item())

    if not gt_scores:
        raise ValueError(
            "No valid ground-truth classes were found in the validation data."
        )

    if not target_scores:
        raise ValueError(
            "The original model did not predict any valid Cityscapes classes."
        )

    dsc_gt = sum(gt_scores) / len(gt_scores)
    dsc_target = sum(target_scores) / len(target_scores)

    return dsc_gt, dsc_target


# ============================================================
# Main
# ============================================================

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

    reproduced_model = load_model(
        model_path=args.model,
        num_classes=num_classes,
        device=device,
    )

    original_model = load_model(
        model_path=args.original_model,
        num_classes=num_classes,
        device=device,
    )

    print("\nStarting evaluation...")

    if args.dataset == "lgg":
        dsc_gt, dsc_target = evaluate_lgg(
            reproduced_model=reproduced_model,
            original_model=original_model,
            data_loader=data_loader,
            device=device,
        )
    else:
        dsc_gt, dsc_target = evaluate_cityscapes(
            reproduced_model=reproduced_model,
            original_model=original_model,
            data_loader=data_loader,
            device=device,
        )

    print("\n===== Reproduced Model Evaluation =====")
    print(f"Dataset: {args.dataset}")
    print(f"dsc_gt:     {dsc_gt:.6f}")
    print(f"dsc_target: {dsc_target:.6f}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
