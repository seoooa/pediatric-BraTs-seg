# Spatially Conditioned Deep Learning for Pediatric Brain Tumor Segmentation

Official code release for **Spatially Conditioned Deep Learning for Pediatric Brain Tumor Segmentation**.

This repository contains the implementation used for pediatric brain tumor segmentation with explicit anatomical spatial conditioning. The released code focuses on preprocessing, training, inference, and evaluation for the proposed anatomy-aware model path.

## Abstract

Pediatric brain tumor segmentation is constrained by severe data scarcity, high morphological heterogeneity, and the lack of methods that explicitly leverage anatomical spatial context, despite the clinical practice of interpreting pediatric tumors through their spatial relationships with surrounding neuroanatomical structures. We propose an anatomy-aware segmentation framework that conditions an nnU-Net backbone on structured anatomical priors, automatically extracted from multi-parametric MRI via SynthSeg 2.0 and injected into the decoder through a modified Spatially-Adaptive Normalization (SPADE) module. Trained on BraTS-PEDs 2025 (162 cases) and evaluated on the fully held-out BraTS-PEDs 2023 test set (99 cases), the proposed method consistently outperforms all compared baselines, achieving an average lesion-wise Dice of 0.764, approximately 23% above the strongest baseline, with the largest gains in peritumoral edema, enhancing tumor, and non-enhancing tumor. Ablation experiments confirm that Gaussian smoothing and deeper SPADE conditioning are the primary performance drivers. These results establish explicit anatomical conditioning as a meaningful direction for AI-assisted pediatric neuro-oncology.

## Overview

The proposed model conditions a BraTS-style nnU-Net segmentation pipeline on anatomical priors derived from SynthSeg 2.0. The anatomical information is injected through a modified SPADE module, allowing the decoder to use spatial neuroanatomical context while preserving MRI appearance modeling in the encoder.

The released implementation includes:

- raw NIfTI preprocessing into NumPy training arrays
- NVIDIA DALI-based data loading
- training and inference entrypoints
- the proposed `brats22_model.py` model path
- Dice evaluation utilities
- BraTS lesion-wise metric code retained as an evaluation dependency

## Repository Structure

```text
.
|-- main.py                         # Main training, evaluation, and prediction entrypoint
|-- preprocess.py                   # NIfTI preprocessing script
|-- evaluate.py                     # Simple Dice evaluation helper
|-- requirements.txt                # Python dependencies
|-- scripts/
|   |-- train.py                    # Training wrapper
|   `-- inference.py                # Inference wrapper
|-- data_preprocessing/             # Resampling, cropping, normalization, and channel assembly
|-- data_loading/                   # DALI data pipelines
|-- nnunet/                         # Model, loss, and metric implementations
|-- BraTS-2023-Metrics-main/        # Lesion-wise BraTS metric implementation
|-- data/                           # Local data placeholder, ignored by git
|-- results/                        # Local outputs, ignored by git
`-- checkpoints/                    # Local checkpoints, ignored by git
```

## Environment

The project is intended to run in a Python 3.10 environment with CUDA-enabled PyTorch.

```bash
uv venv --python 3.10
uv pip install -r requirements.txt
```

The dataloader uses NVIDIA DALI. If the default DALI package in `requirements.txt` does not match your CUDA/PyTorch stack, replace it with the DALI build appropriate for your system.

## Data

This repository does not include BraTS-PEDs data, SynthSeg outputs, checkpoints, or generated predictions. These files are ignored by git.

The expected input is a BraTS/MSD-style dataset with a `dataset.json` file and subject-level NIfTI paths. For the proposed method, each case should contain the four MRI modalities and an anatomical prior generated separately with SynthSeg 2.0.

Expected channel concept:

1. T1
2. T1CE
3. T2
4. FLAIR
5. SynthSeg anatomical label map

During preprocessing with `--ohe`, the code adds a foreground/brain mask channel and preserves the anatomical prior as the final channel. The proposed model therefore operates on:

```text
[T1, T1CE, T2, FLAIR, brain mask, anatomical prior]
```

## Preprocessing

Example:

```bash
python preprocess.py \
  --data /path/to/raw_dataset_root \
  --results /path/to/preprocessed_output \
  --exec_mode training \
  --task 11 \
  --dim 3 \
  --ohe
```

The preprocessing step writes `.npy` arrays and `config.pkl` to the selected output directory.

## Training

The proposed paper model path is enabled with:

```text
--brats --brats22_model
```

The wrapper script appends these flags automatically:

```bash
python scripts/train.py \
  --task 11 \
  --gpus 1 \
  --fold 0 \
  --dim 3 \
  --results ./results
```

Equivalent direct entrypoint:

```bash
python main.py \
  --exec_mode train \
  --task 11 \
  --gpus 1 \
  --fold 0 \
  --dim 3 \
  --brats \
  --brats22_model \
  --save_ckpt \
  --deep_supervision \
  --results ./results
```

For a specific GPU, set `CUDA_VISIBLE_DEVICES` before running. For example, to use physical GPU 1:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python scripts/train.py \
  --task 11 \
  --gpus 1 \
  --fold 0 \
  --dim 3 \
  --results ./results
```

## Inference

```bash
python scripts/inference.py \
  --data /path/to/preprocessed_data \
  --task 11 \
  --fold 0 \
  --dim 3 \
  --ckpt_path /path/to/checkpoint.ckpt \
  --save_preds
```

The wrapper also appends `--brats --brats22_model` automatically.

## Evaluation

For a quick Dice evaluation:

```bash
python evaluate.py \
  --preds /path/to/predictions \
  --lbls /path/to/labels
```

The `BraTS-2023-Metrics-main/` directory contains the lesion-wise metric implementation used for BraTS-style reporting.

## Notes

- SynthSeg 2.0 is not included in this repository and must be run separately to generate anatomical priors.
- Private datasets, checkpoints, preprocessed arrays, predictions, and logs should remain outside git.
- This release keeps the proposed model path and the utilities needed to reproduce the main anatomy-conditioned workflow.

## Citation

Please cite the paper if you use this code:

```bibtex
@article{spatially_conditioned_pediatric_brain_tumor_segmentation,
  title   = {Spatially Conditioned Deep Learning for Pediatric Brain Tumor Segmentation},
  author  = {TBD},
  journal = {TBD},
  year    = {TBD}
}
```

## Acknowledgements

This code builds on components from NVIDIA nnU-Net-style BraTS examples, MONAI, PyTorch Lightning, NVIDIA DALI, and BraTS lesion-wise evaluation utilities.
