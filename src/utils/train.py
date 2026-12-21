from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# Training settings
# ============================================================

NUM_EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

SCHEDULER_T_MAX = 100
SCHEDULER_ETA_MIN = 0


# ============================================================
# Dice Loss for LGG
# ============================================================

class LGGDiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.

    pred:
        [B, 2, H, W] - Softmax probabilities

    target:
        [B, 2, H, W] - One-hot masks
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        intersection = (pred * target).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1.0 - dice


# ============================================================
# Dice Loss for Cityscapes
# ============================================================

class CityscapesDiceLoss(nn.Module):
    """
    Multiclass Dice Loss for Cityscapes.

    pred:
        [B, 19, H, W] - Softmax probabilities

    target:
        [B, H, W] - trainIds (0-18), ignore label (255)
    """

    def __init__(
        self,
        num_classes=19,
        ignore_index=255,
        smooth=1e-6,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, pred, target):
        valid_mask = (target != self.ignore_index).float()

        total_loss = pred.new_tensor(0.0)
        valid_classes = 0

        for class_id in range(self.num_classes):
            target_class = (target == class_id).float()
            pred_class = pred[:, class_id, :, :]

            # Exclude ignored pixels.
            pred_class = pred_class * valid_mask
            target_class = target_class * valid_mask

            intersection = (pred_class * target_class).sum()

            denominator = (
                pred_class.sum() + target_class.sum()
            )

            dice = (
                2.0 * intersection + self.smooth
            ) / (
                denominator + self.smooth
            )

            # Exclude classes absent from both prediction and target.
            if target_class.sum() > 0 or pred_class.sum() > 0:
                total_loss += 1.0 - dice
                valid_classes += 1

        if valid_classes == 0:
            return pred.sum() * 0.0

        return total_loss / valid_classes


# ============================================================
# Training
# ============================================================

def train_model(
    model,
    train_loader,
    dataset_name,
    output_path,
    device=None,
):
    """
    Train a segmentation model.

    Args:
        model:
            U-Net model.

        train_loader:
            Training DataLoader (batch_size=16).

        dataset_name:
            "lgg" or "cityscapes".

        output_path:
            Path to save the best checkpoint.

        device:
            Training device. Automatically selected if None.

    Returns:
        history:
            List of epoch-wise training losses.
    """

    dataset_name = dataset_name.lower()

    if dataset_name not in ("lgg", "cityscapes"):
        raise ValueError(
            "dataset_name must be 'lgg' or 'cityscapes'."
        )

    if len(train_loader) == 0:
        raise ValueError("The training DataLoader is empty.")

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    model = model.to(device)

    # Select Dice Loss.
    if dataset_name == "lgg":
        criterion = LGGDiceLoss()
    else:
        criterion = CityscapesDiceLoss()

    # Optimizer: Adam with default parameters.
    trainable_params = [
        param for param in model.parameters()
        if param.requires_grad
    ]

    if not trainable_params:
        raise ValueError("The model has no trainable parameters.")

    optimizer = optim.Adam(
        trainable_params,
        lr=LEARNING_RATE,
    )

    # Learning rate scheduler.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=SCHEDULER_T_MAX,
        eta_min=SCHEDULER_ETA_MIN,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    history = []

    print(f"Device: {device}")
    print(f"Dataset: {dataset_name}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Initial learning rate: {LEARNING_RATE}")
    print(f"Loss: Dice Loss")

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(NUM_EPOCHS):
        model.train()

        total_loss = 0.0

        for batch in train_loader:

            if dataset_name == "lgg":
                # LGG:
                # image, mask, mask_label, image_path, mask_path
                image, mask, _, *_ = batch
                mask = mask.to(device)

            else:
                # Cityscapes:
                # image, mask_label, image_path, mask_path
                image, mask_label, *_ = batch
                mask_label = mask_label.to(device)

            image = image.to(device)

            # Forward.
            optimizer.zero_grad()

            pred = model(image)

            # Calculate Dice Loss.
            if dataset_name == "lgg":
                loss = criterion(pred, mask)
            else:
                loss = criterion(pred, mask_label)

            # Backward and update.
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Average training loss.
        epoch_loss = total_loss / len(train_loader)

        # Update learning rate after each epoch.
        scheduler.step()

        history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss,
        })

        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Loss: {epoch_loss:.6f} "
            f"LR: {current_lr:.8f}"
        )

        # Save the model with the lowest training loss.
        if epoch_loss < best_loss:
            best_loss = epoch_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": epoch_loss,
                },
                output_path,
            )

            print(f"  Best model saved: {output_path}")

    print("Training finished.")
    print(f"Best training loss: {best_loss:.6f}")

    return history
