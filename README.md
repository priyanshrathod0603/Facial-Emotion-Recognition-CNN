# Facial Emotion Recognition System

A PyTorch convolutional neural network (CNN) trained to classify facial expressions in the FER-2013 dataset into seven categories. This repository contains the original executed notebook, exported results from its saved outputs, and instructions for reproducing training and inference.

> **Recorded test accuracy: 56.46%** on 7,178 test images. The best validation accuracy was **56.91%** at epoch **49** of 50. These are results from the saved notebook run, not a guarantee of performance on other images or populations.

## Project overview

The project explores supervised multi-class facial-expression classification. It covers dataset loading, preprocessing, augmentation, a stratified validation split, class-weighted training, checkpoint selection, test evaluation, and single-image prediction.

Facial expression labels are not reliable measurements of a person's internal emotional state. This work is an educational experiment and should not be used to make decisions about people.

## Problem statement and objectives

FER-2013 images are small, grayscale face crops with uneven class frequencies. The objective is to train and evaluate a CNN that predicts one of the dataset's seven expression labels while documenting its limitations and per-class performance.

Project objectives:

- Build a reproducible PyTorch image-classification workflow.
- Use training-only augmentation and a stratified validation split.
- Address class imbalance with weighted cross-entropy.
- Select a checkpoint using validation accuracy and report held-out test results.
- Preserve the executed notebook and its genuine visual outputs.

## Emotion categories

The class order comes from `torchvision.datasets.ImageFolder` and is also stored in the checkpoint metadata:

| Index | Label |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

Keep this order consistent when interpreting model outputs.

## Dataset

The notebook was run with the FER-2013 files available at `/kaggle/input/datasets/msambare/fer2013`. The dataset is not included in this repository. Attach the dataset in Kaggle or obtain a copy from the [FER-2013 Kaggle dataset page](https://www.kaggle.com/datasets/msambare/fer2013), subject to its terms.

The expected layout is:

```text
fer2013/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    └── [same seven class folders]
```

The saved run contains 28,709 images in `train/` and 7,178 in `test/`. The training folder was split into 25,838 training images and 2,871 validation images (90:10, stratified, seed 42). The supplied test folder remained separate for final evaluation. Do not upload the dataset to this repository.

## Technologies

- Python
- PyTorch and Torchvision
- NumPy
- Matplotlib
- Pillow
- Scikit-learn
- Jupyter (for running the notebook locally)
- Kaggle Notebooks (the recorded run used a Tesla T4 GPU)

The notebook does not import pandas, seaborn, or OpenCV. `facenet-pytorch` is an optional dependency used only by the optional external-image MTCNN face-cropping path; it is not needed for training or the core inference flow.

## CNN architecture

The notebook defines `EmotionCNN`, a custom CNN accepting `[batch, 3, 48, 48]` tensors and returning seven logits:

1. Two 3×3 convolution layers (32 channels), each followed by BatchNorm and ReLU; 2×2 max pooling and 0.20 `Dropout2d`.
2. Two 3×3 convolution layers (64 channels), each followed by BatchNorm and ReLU; max pooling and 0.25 `Dropout2d`.
3. Two 3×3 convolution layers (128 channels), each followed by BatchNorm and ReLU; max pooling and 0.30 `Dropout2d`.
4. One 3×3 convolution (192 channels), BatchNorm, and ReLU.
5. Adaptive average pooling to 1×1, flattening, a 192→128 linear layer with ReLU and 0.40 dropout, then a 128→7 output layer.

Convolutions use padding 1 and no bias. The model was implemented and trained with PyTorch.

## Preprocessing and augmentation

FER-2013 images are grayscale. The pipeline converts them to three-channel RGB tensors for a consistent model input; this duplicates grayscale information and does **not** add color information.

Both training and evaluation resize images to 48×48, convert them to tensors, and normalize each channel with mean and standard deviation 0.5. Training images additionally receive a random horizontal flip (probability 0.5) and random rotation (up to 10 degrees). Validation and test transforms are deterministic and do not augment.

## Training configuration

| Setting | Value |
|---|---|
| Maximum/completed epochs | 50 / 50 |
| Batch size | 64 |
| DataLoader workers | 0 |
| Random seed | 42 |
| Loss | Weighted cross-entropy |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Scheduler | ReduceLROnPlateau, mode `max`, factor 0.5, patience 2 |
| Early-stopping patience | 10 epochs without validation improvement |
| Checkpoint selection | Highest validation accuracy |

The checkpoint path in the recorded Kaggle run was `/kaggle/working/best_emotion_rgb_cnn.pth`.

## Evaluation and recorded results

The saved notebook evaluates the selected best-validation checkpoint on the held-out test set. In the recorded run, the selected checkpoint was from epoch 49.

| Metric | Recorded value |
|---|---:|
| Final epoch training accuracy | 55.36% |
| Best validation accuracy | 56.91% (epoch 49) |
| Final epoch validation accuracy | 56.64% |
| Test accuracy | 56.46% |
| Test samples | 7,178 |
| Training epochs completed | 50 |

The 55.36% training accuracy is the value printed for epoch 50; it is not presented as the best training accuracy across epochs. Results can vary with software, hardware, random operations, and dataset versions.

### Classification report

The values below are copied from the notebook's saved `classification_report` output (rounded there to two decimal places).

| Class / average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Angry | 0.49 | 0.38 | 0.43 | 958 |
| Disgust | 0.25 | 0.74 | 0.37 | 111 |
| Fear | 0.35 | 0.12 | 0.18 | 1,024 |
| Happy | 0.85 | 0.81 | 0.83 | 1,774 |
| Neutral | 0.51 | 0.62 | 0.56 | 1,233 |
| Sad | 0.39 | 0.48 | 0.43 | 1,247 |
| Surprise | 0.67 | 0.84 | 0.74 | 831 |
| Macro average | 0.50 | 0.57 | 0.50 | 7,178 |
| Weighted average | 0.56 | 0.56 | 0.55 | 7,178 |

The strongest F1-score is for Happy (0.83); Fear is the weakest (0.18). Disgust has high recall (0.74) but low precision (0.25), with only 111 test examples. The report visualization below is generated from these saved report values.

### Training curves

Exported from the actual training-history plot saved in the notebook output:

![Recorded training and validation loss and accuracy curves](results/training_curves.png)

### Test confusion matrix

Exported from the actual confusion-matrix plot saved in the notebook output. Rows represent true labels and columns represent predictions.

![FER-2013 test confusion matrix from the saved notebook output](results/confusion_matrix.png)

### Classification report visualization

Rendered from the actual per-class report printed by the notebook:

![Classification report from the saved notebook output](results/classification_report.png)

## Installation

Use Python 3.10 or newer and install a PyTorch/Torchvision build compatible with your operating system and hardware. For CUDA, follow the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you plan to use the optional MTCNN face-cropping feature, install `facenet-pytorch` separately:

```bash
python -m pip install facenet-pytorch
```

## How to run

1. Place the dataset in the expected folder layout and update `DATASET_DIR` in the notebook if needed.
2. Open `notebooks/emotion-classifier-by-pytorch.ipynb` in Jupyter or Kaggle.
3. Run all cells from top to bottom. Training can take a substantial amount of time, especially on CPU.
4. The notebook selects CUDA when available and otherwise uses CPU. The output plots, classification report, and checkpoint are produced by executing the notebook.

The notebook's automatic path discovery searches under `/kaggle/input`; for local execution, set `DATASET_DIR` to the local `fer2013` directory. The checkpoint output path is Kaggle-specific and should be changed to a writable local path when training locally.

## Notebook and inference

The complete executed notebook is [notebooks/emotion-classifier-by-pytorch.ipynb](notebooks/emotion-classifier-by-pytorch.ipynb). It includes dataset validation, model definition, training, evaluation, plots, and demonstrations for a test image and an optional external image.

For inference, use the same `EmotionCNN` definition, class order, and evaluation transform from the notebook. Load the checkpoint, call `model.eval()`, and run a `[1, 3, 48, 48]` tensor under `torch.no_grad()`. Apply softmax to the logits for scores and map the argmax index using the class order above. Softmax scores are not calibrated probabilities of correctness.

## Model checkpoint

The expected filename is `best_emotion_rgb_cnn.pth`. It is **not included** in this repository: inspection found no checkpoint file, and no weights have been generated or substituted. After training, the notebook saves it under `/kaggle/working/`; download it from the Kaggle notebook's Output panel. Otherwise, rerun the training cell to create a checkpoint. See [models/README.md](models/README.md) for checkpoint contents and loading guidance.

Only load checkpoint files from sources you trust.

## Project structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   └── emotion-classifier-by-pytorch.ipynb
├── models/
│   └── README.md
└── results/
    ├── classification_report.png
    ├── confusion_matrix.png
    └── training_curves.png
```

The dataset and trained checkpoint are intentionally not tracked.

## Limitations

- Overall test accuracy is 56.46%, and performance varies substantially across classes.
- FER-2013 is grayscale and small; performance may not generalize to other datasets, image conditions, or populations.
- Face pose, occlusion, lighting, image quality, and ambiguous labels can affect predictions.
- An expression category is not a definitive measure of a person's feelings or intent.
- Softmax confidence is not calibrated.

Do not use this model for hiring, education, medical, legal, policing, insurance, or other high-impact decisions. Obtain consent before processing identifiable face images and handle them as sensitive data.

## Future improvements

- Compare against stronger architectures and evaluate calibration.
- Save machine-readable metrics and confusion-matrix values alongside plots.
- Run multiple seeds and report uncertainty.
- Evaluate robustness and class performance on suitable independent datasets.
- Add a real inference application with privacy, consent, and clear limitations.

## Author

[priyanshrathod0603](https://github.com/priyanshrathod0603)

## Kaggle notebook

No public Kaggle notebook URL was present in the supplied notebook metadata, so a Kaggle notebook link cannot be verified or included. The executed notebook is preserved in this repository at [notebooks/emotion-classifier-by-pytorch.ipynb](notebooks/emotion-classifier-by-pytorch.ipynb).

## GitHub repository

[priyanshrathod0603/Facial-Emotion-Recognition-CNN](https://github.com/priyanshrathod0603/Facial-Emotion-Recognition-CNN)
