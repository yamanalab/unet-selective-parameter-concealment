# U-Net Model Reproduction

This repository provides the source code used to conduct the experiments reported in the paper "Effective U-Net Model Protection through Selective Parameter
Concealment".

The code supports two datasets:
- LGG MRI Segmentation
- Cityscapes

## Directory Structure

```text
.
├── src/
│   ├── models/
│   │   └── unet.py
│   ├── datasets/
│   │   ├── cityscapes.py
│   │   └── lgg.py
│   ├── utils/
│   │   ├── train.py
│   │   └── reproduce.py
│   ├── train.py
│   ├── reproduce.py
│   ├── test_original.py
│   └── test_reproduced.py
├── data/
│   ├── lgg/
│   │   └── kaggle_3m/
│   └── cityscapes/
├── LICENSE
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.9
- PyTorch 2.5.1
- torchvision 0.20.1
- NumPy 2.1.3
- pandas 2.2.3
- Pillow 11.0.0

## Dataset Preparation

The datasets are not included in this repository. Please download them separately and place them in the following directories.

### LGG MRI Segmentation

Dataset: [LGG MRI Segmentation (Kaggle)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)

Download and extract the dataset using the Kaggle CLI:

```bash
python -m pip install kaggle

mkdir -p data/lgg

kaggle datasets download \
    -d mateuszbuda/lgg-mri-segmentation \
    -p data/lgg \
    --unzip
```

The extracted dataset should be located at:

```text
data/lgg/kaggle_3m/
```

The LGG dataset split CSV files are generated automatically when needed.

### Cityscapes

Dataset: [Cityscapes](https://www.cityscapes-dataset.com/)

An account and acceptance of the dataset terms are required to download the data.

Install the Cityscapes scripts and download the required archives:

```bash
python -m pip install cityscapesscripts

mkdir -p data/cityscapes

csDownload -d data/cityscapes \
    leftImg8bit_trainvaltest.zip \
    gtFine_trainvaltest.zip
```

Extract the downloaded archives:

```bash
unzip data/cityscapes/leftImg8bit_trainvaltest.zip \
    -d data/cityscapes

unzip data/cityscapes/gtFine_trainvaltest.zip \
    -d data/cityscapes
```

The expected directory structure is:

```text
data/cityscapes/
├── leftImg8bit/
│   ├── train/
│   └── val/
└── gtFine/
    ├── train/
    └── val/
```

The code uses the `*_gtFine_labelIds.png` annotation files.

## Usage

Run all commands from the repository root directory.

### 1. Train an Original U-Net

Train the original U-Net model:

```bash
python src/train.py \
    --dataset lgg \
    --output outputs/lgg_original.pth \
    --seed 42
```

For Cityscapes:

```bash
python src/train.py \
    --dataset cityscapes \
    --output outputs/cityscapes_original.pth \
    --seed 42
```

Arguments:

| Argument | Description |
|---|---|
| `--dataset` | Dataset (`lgg` or `cityscapes`) |
| `--output` | Output checkpoint path |
| `--seed` | Random seed (optional) |

### 2. Reproduce a U-Net Model

Reproduce the original model using selected hidden blocks:

```bash
python src/reproduce.py \
    --dataset lgg \
    --original-model outputs/lgg_original.pth \
    --hidden-blocks 1 \
    --freeze \
    --output outputs/lgg_reproduced_b1.pth \
    --seed 42
```

For Cityscapes:

```bash
python src/reproduce.py \
    --dataset cityscapes \
    --original-model outputs/cityscapes_original.pth \
    --hidden-blocks 1 \
    --freeze \
    --output outputs/cityscapes_reproduced_b1.pth \
    --seed 42
```

Arguments:

| Argument | Description |
|---|---|
| `--dataset` | Dataset (`lgg` or `cityscapes`) |
| `--original-model` | Path to the original model checkpoint |
| `--hidden-blocks` | Hidden block number(s) (1–9) |
| `--freeze` | Freeze copied modules (optional) |
| `--data-size` | Number of training images (optional; uses all available images by default) |
| `--output` | Output checkpoint path |
| `--seed` | Training seed (optional) |

Multiple hidden blocks can be specified:

```bash
--hidden-blocks 1 2 3
```

If `--freeze` is omitted, copied modules are also trainable.

### 3. Evaluate the Original Model

Evaluate the original model on the test/validation dataset:

```bash
python src/test_original.py \
    --dataset lgg \
    --model outputs/lgg_original.pth
```

For Cityscapes:

```bash
python src/test_original.py \
    --dataset cityscapes \
    --model outputs/cityscapes_original.pth
```

Arguments:

| Argument | Description |
|---|---|
| `--dataset` | Dataset (`lgg` or `cityscapes`) |
| `--model` | Path to the original model checkpoint |

### 4. Evaluate the Reproduced Model

Evaluate the reproduced model against both the ground truth and the original model's predictions:

```bash
python src/test_reproduced.py \
    --dataset lgg \
    --model outputs/lgg_reproduced_b1.pth \
    --original-model outputs/lgg_original.pth
```

For Cityscapes:

```bash
python src/test_reproduced.py \
    --dataset cityscapes \
    --model outputs/cityscapes_reproduced_b1.pth \
    --original-model outputs/cityscapes_original.pth
```

Arguments:

| Argument | Description |
|---|---|
| `--dataset` | Dataset (`lgg` or `cityscapes`) |
| `--model` | Path to the reproduced model checkpoint |
| `--original-model` | Path to the original model checkpoint |

## Notes

- All commands should be executed from the repository root directory.
- Checkpoints are saved in the `outputs/` directory by default when an output path is not specified (where supported).
- The code automatically uses CUDA when available; otherwise, it uses CPU.
- The LGG split CSV files are generated automatically when required.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.