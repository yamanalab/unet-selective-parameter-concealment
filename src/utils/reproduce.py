from pathlib import Path

import torch

from utils.train import train_model


# Mapping from block numbers to model modules.
BLOCK_GROUPS = {
    1: ["TCB1"],
    2: ["TCB2"],
    3: ["TCB3"],
    4: ["TCB4"],
    5: ["TCB5"],
    6: ["TCB6", "UC1"],
    7: ["TCB7", "UC2"],
    8: ["TCB8", "UC3"],
    9: ["TCB9", "UC4", "conv1"],
}


def load_checkpoint(model, checkpoint_path, device):
    """
    Load an original model checkpoint.

    Supports both:
      - A checkpoint containing 'model_state_dict'
      - A raw model state_dict
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    return model


def get_hidden_modules(hidden_blocks):
    """
    Convert block numbers (1-9) into model module names.
    """
    if not hidden_blocks:
        raise ValueError(
            "At least one hidden block number must be specified."
        )

    invalid_blocks = [
        block for block in hidden_blocks
        if block not in BLOCK_GROUPS
    ]

    if invalid_blocks:
        raise ValueError(
            f"Invalid block number(s): {invalid_blocks}. "
            "Block numbers must be between 1 and 9."
        )

    # Remove duplicate block numbers while preserving order.
    hidden_blocks = list(dict.fromkeys(hidden_blocks))

    hidden_modules = []

    for block in hidden_blocks:
        hidden_modules.extend(BLOCK_GROUPS[block])

    return hidden_blocks, hidden_modules


def copy_model_parameters(
    original_model,
    reproduced_model,
    hidden_modules
):
    """
    Copy parameters from the original model to the reproduced model.

    Modules specified as hidden_modules are not copied.
    They retain their default initialization.
    """
    original_state = original_model.state_dict()
    reproduced_state = reproduced_model.state_dict()

    if set(original_state.keys()) != set(reproduced_state.keys()):
        raise ValueError(
            "The original and reproduced models have different "
            "state_dict keys."
        )

    # Check parameter and buffer shapes.
    for key in original_state:
        if original_state[key].shape != reproduced_state[key].shape:
            raise ValueError(
                f"Shape mismatch for '{key}': "
                f"{original_state[key].shape} vs "
                f"{reproduced_state[key].shape}"
            )

    hidden_keys = {
        key
        for key in original_state
        if any(
            key == module_name
            or key.startswith(module_name + ".")
            for module_name in hidden_modules
        )
    }

    copied_state = {
        key: value
        for key, value in original_state.items()
        if key not in hidden_keys
    }

    # Load only non-hidden parameters and buffers.
    reproduced_model.load_state_dict(
        copied_state,
        strict=False
    )

    copied_modules = [
        name
        for name, _ in reproduced_model.named_children()
        if name not in hidden_modules
    ]

    return reproduced_model, copied_modules


def set_trainable_parameters(
    model,
    hidden_modules,
    freeze=False
):
    """
    Configure trainable parameters.

    If freeze=True:
        Copied modules are frozen.
        Hidden modules remain trainable.

    If freeze=False:
        All modules are trainable.
    """
    # Reset all parameters to trainable.
    for parameter in model.parameters():
        parameter.requires_grad = True

    if not freeze:
        return

    # Freeze copied modules.
    for name, module in model.named_children():
        if name not in hidden_modules:
            for parameter in module.parameters():
                parameter.requires_grad = False

    # Keep copied modules in evaluation mode.
    frozen_modules = [
        module
        for name, module in model.named_children()
        if name not in hidden_modules
    ]

    if hasattr(model, "_frozen_modules_hook"):
        model._frozen_modules_hook.remove()

    def keep_frozen_modules_in_eval_mode(module, inputs):
        for frozen_module in frozen_modules:
            frozen_module.eval()

    model._frozen_modules_hook = model.register_forward_pre_hook(
        keep_frozen_modules_in_eval_mode
    )


def prepare_reproduced_model(
    original_model,
    reproduced_model,
    hidden_blocks,
    freeze=False
):
    """
    Prepare a reproduced model.

    1. Convert block numbers into module names.
    2. Copy all non-hidden modules.
    3. Configure trainable parameters.
    """
    hidden_blocks, hidden_modules = get_hidden_modules(
        hidden_blocks
    )

    reproduced_model, copied_modules = copy_model_parameters(
        original_model=original_model,
        reproduced_model=reproduced_model,
        hidden_modules=hidden_modules
    )

    set_trainable_parameters(
        model=reproduced_model,
        hidden_modules=hidden_modules,
        freeze=freeze
    )

    print("\n===== Reproduction Configuration =====")
    print("Hidden block numbers:", hidden_blocks)
    print("Hidden modules:", hidden_modules)
    print("Copied modules:", copied_modules)
    print("Freeze copied modules:", freeze)

    if freeze:
        print("Trainable modules:", hidden_modules)
    else:
        print("Trainable modules: All modules")

    print("======================================\n")

    return reproduced_model


def reproduce_model(
    original_model,
    reproduced_model,
    train_loader,
    dataset_name,
    hidden_blocks,
    output_path,
    freeze=False,
    device=None
):
    """
    Prepare and train a reproduced model.
    """
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    original_model.to(device)
    reproduced_model.to(device)

    reproduced_model = prepare_reproduced_model(
        original_model=original_model,
        reproduced_model=reproduced_model,
        hidden_blocks=hidden_blocks,
        freeze=freeze
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Starting reproduction training...")
    print("Dataset:", dataset_name)
    print("Device:", device)
    print("Output:", output_path)

    train_model(
        model=reproduced_model,
        train_loader=train_loader,
        dataset_name=dataset_name,
        output_path=str(output_path),
        device=device
    )

    return reproduced_model
