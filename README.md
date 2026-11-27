# FER-2013 Emotion Recognition using PyTorch

A deep-learning project that trains a custom Convolutional Neural
Network (CNN) to classify facial expressions into seven emotion
categories using the FER-2013 dataset.

The project is implemented in a Kaggle Jupyter Notebook with PyTorch. It
includes dataset validation, image preprocessing, a stratified
train/validation split, class-imbalance handling, CNN training, early
stopping, best-checkpoint saving, test-set evaluation, a classification
report, a confusion matrix, and prediction on individual images.

> **Current recorded result:** 56.46% test accuracy on 7,178 held-out
> test images.\
> **Best recorded validation accuracy:** 56.91% at epoch 49.\
> These are the results recorded in the uploaded notebook. They are not
> a guarantee of performance on other datasets, cameras, people, or
> real-world conditions.

------------------------------------------------------------------------

## Contents

1.  [Project overview](#1-project-overview)
2.  [What this project does](#2-what-this-project-does)
3.  [Dataset](#3-dataset)
4.  [Emotion classes and label
    mapping](#4-emotion-classes-and-label-mapping)
5.  [Dataset split](#5-dataset-split)
6.  [Technology stack](#6-technology-stack)
7.  [Project workflow](#7-project-workflow)
8.  [Image preprocessing](#8-image-preprocessing)
9.  [Class imbalance and class
    weights](#9-class-imbalance-and-class-weights)
10. [CNN architecture](#10-cnn-architecture)
11. [Training configuration](#11-training-configuration)
12. [Understanding epochs: 25 vs 50](#12-understanding-epochs-25-vs-50)
13. [Loss function, optimizer, and
    scheduler](#13-loss-function-optimizer-and-scheduler)
14. [How training works](#14-how-training-works)
15. [Evaluation metrics explained](#15-evaluation-metrics-explained)
16. [Recorded results](#16-recorded-results)
17. [Understanding the confusion
    matrix](#17-understanding-the-confusion-matrix)
18. [Predicting an image](#18-predicting-an-image)
19. [Using a colour photograph](#19-using-a-colour-photograph)
20. [Model checkpoint](#20-model-checkpoint)
21. [How to run the notebook on
    Kaggle](#21-how-to-run-the-notebook-on-kaggle)
22. [Run locally](#22-run-locally)
23. [Repository structure](#23-repository-structure)
24. [GitHub upload instructions](#24-github-upload-instructions)
25. [Troubleshooting](#25-troubleshooting)
26. [Limitations and responsible
    use](#26-limitations-and-responsible-use)
27. [Future improvements](#27-future-improvements)
28. [Learning outcomes](#28-learning-outcomes)
29. [References](#29-references)

------------------------------------------------------------------------

## 1. Project overview

Facial expressions can provide visual signals that are associated with
emotions. In this project, a CNN learns patterns from face images and
predicts one of seven expression labels.

The model takes a face image, processes it through convolutional layers,
and produces seven output scores. A softmax operation can convert those
scores into probabilities. The class with the highest score is selected
as the predicted class.

### Project facts

  Item                        Details
  --------------------------- ----------------------------------
  Project                     FER-2013 Emotion Recognition
  Task                        Multi-class image classification
  Framework                   PyTorch
  Model                       Custom CNN (`EmotionCNN`)
  Dataset                     FER-2013
  Input size                  48 × 48 pixels
  Input channels              3 (RGB tensor)
  Number of classes           7
  Training samples            25,838
  Validation samples          2,871
  Test samples                7,178
  Configured maximum epochs   50
  Epochs completed            50
  Best validation accuracy    56.91%
  Test accuracy               56.46%
  Best validation epoch       49
  Recorded hardware           NVIDIA Tesla T4 GPU on Kaggle

### Important note about RGB

The original FER-2013 images are grayscale. The notebook converts each
image to three channels using `convert("RGB")` so the model has a
consistent three-channel input and can accept colour photographs in the
inference pipeline.

**Converting a grayscale image to RGB does not add real colour
information.** The model was trained on grayscale facial-expression
information replicated across three channels. It can technically accept
a colour image, but it has not learned colour-specific emotion cues from
this training dataset.

------------------------------------------------------------------------

## 2. What this project does

The notebook follows a complete image-classification workflow:

1.  Imports the required Python and machine-learning libraries.
2.  Sets random seeds for more reproducible experiments.
3.  Detects whether CUDA is available and selects the device.
4.  Locates and validates the FER-2013 directory.
5.  Reads images using `torchvision.datasets.ImageFolder`.
6.  Converts images to RGB tensors and resizes them to 48 × 48.
7.  Applies data augmentation to training images.
8.  Creates a stratified 90:10 training/validation split from the
    supplied training folder.
9.  Calculates class weights to reduce the effect of class imbalance.
10. Builds a custom CNN.
11. Trains the network using AdamW and weighted cross-entropy loss.
12. Adjusts the learning rate when validation accuracy stops improving.
13. Saves the best validation checkpoint and uses early stopping.
14. Evaluates the selected checkpoint once on the held-out test set.
15. Prints accuracy and a per-class classification report.
16. Displays a confusion matrix.
17. Demonstrates prediction on a random test image.
18. Provides an optional pipeline for predicting from an external colour
    image.

------------------------------------------------------------------------

## 3. Dataset

This notebook uses the FER-2013 directory structure provided by the
Kaggle dataset attached to the notebook.

The path used in the recorded run was:

``` text
/kaggle/input/datasets/msambare/fer2013
```

The notebook expects this structure:

``` text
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
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

Each emotion folder contains the image files belonging to that class.
`ImageFolder` uses the folder names as labels.

### Why the folder structure matters

`ImageFolder` expects one subfolder per class. If the directory path is
wrong, or if the class folders are missing, the dataset will not load
correctly.

The notebook checks that both `train/` and `test/` exist. It also checks
that the class-to-index mapping is identical for training and testing.
This helps prevent a situation where the same numeric label represents
different emotions in the two splits.

### Dataset counts from the notebook

-   Training folder: 28,709 images.
-   Test folder: 7,178 images.
-   Total images read from these two folders: 35,887.

The 28,709 images in the training folder are split again into training
and validation subsets. The test folder is kept separate for final
evaluation.

------------------------------------------------------------------------

## 4. Emotion classes and label mapping

The notebook detected these seven classes:

    Numeric label Emotion
  --------------- ----------
                0 Angry
                1 Disgust
                2 Fear
                3 Happy
                4 Neutral
                5 Sad
                6 Surprise

The class order is obtained from `ImageFolder.classes`. Do not manually
change this order when interpreting predictions or loading the
checkpoint. A mismatch between model output positions and class names
would produce incorrect labels.

The model returns seven scores for each image. For example, output
position `3` maps to `happy` in this notebook.

------------------------------------------------------------------------

## 5. Dataset split

The notebook uses `train_test_split` with stratification:

``` python
train_indices, val_indices = train_test_split(
    all_indices,
    test_size=0.10,
    random_state=SEED,
    stratify=all_targets
)
```

### What does stratified splitting mean?

A normal random split may accidentally place too many examples of one
emotion in training and too few in validation.

A **stratified split** tries to preserve the class proportions in both
subsets. This is especially useful here because some emotion classes
have far fewer images than others.

### Actual split

  ------------------------------------------------------------------------
  Split                             Number of images Purpose
  --------------------- ---------------------------- ---------------------
  Training                                    25,838 Updates model weights

  Validation                                   2,871 Tracks generalisation
                                                     and selects the best
                                                     checkpoint

  Test                                         7,178 Final held-out
                                                     evaluation

  **Total**                               **35,887** All images in the
                                                     supplied train and
                                                     test folders
  ------------------------------------------------------------------------

The validation set is 10% of the original 28,709-image training folder.
The supplied test folder is not included in that split.

### Why three splits?

-   **Training set:** The model learns from these images. Gradients
    update the model parameters.
-   **Validation set:** The model is evaluated on these images during
    training. Validation results guide checkpoint selection,
    learning-rate scheduling, and early stopping. Validation images are
    not used for gradient updates.
-   **Test set:** This is held out until final evaluation. It estimates
    performance on unseen examples from the same dataset distribution.

Do not repeatedly tune the model against the test set. Doing so turns
the test set into another validation set and makes the final test result
less independent.

------------------------------------------------------------------------

## 6. Technology stack

  Technology         Use in this project
  ------------------ -------------------------------------------------
  Python             Main programming language
  PyTorch            Neural-network model, loss, optimizer, training
  Torchvision        ImageFolder and image transformations
  NumPy              Array and label operations
  Matplotlib         Sample images and training plots
  Pillow (PIL)       Image loading and RGB conversion
  Scikit-learn       Stratified split and evaluation metrics
  Kaggle Notebooks   Hosted notebook execution and GPU runtime
  CUDA               GPU acceleration when available

The recorded notebook environment reported:

``` text
PyTorch:     2.10.0+cu128
Torchvision: 0.25.0+cu128
Device:      cuda
GPU:         Tesla T4
```

These are the versions and device reported by the saved notebook run,
not a guarantee that every Kaggle session or local machine will use the
same versions.

------------------------------------------------------------------------

## 7. Project workflow

The complete pipeline can be understood as:

``` text
FER-2013 image folders
          |
          v
     ImageFolder
          |
          v
  RGB conversion + resize
          |
          v
 Training augmentation
          |
          v
 Stratified train/validation split
          |
          v
       DataLoader
          |
          v
       EmotionCNN
          |
          v
 Weighted Cross-Entropy Loss
          |
          v
      Backpropagation
          |
          v
       AdamW update
          |
          v
 Validation evaluation
          |
          v
 Scheduler + best checkpoint
          |
          v
 Load best checkpoint
          |
          v
 Held-out test evaluation
          |
          v
 Accuracy + classification report
          |
          v
      Confusion matrix
```

### Training versus inference

**Training** is the learning phase. Images and correct labels are passed
through the network, loss is calculated, and model weights are updated.

**Inference** is the prediction phase. A trained model receives an image
and produces scores or probabilities. No model-weight updates are
performed.

------------------------------------------------------------------------

## 8. Image preprocessing

The model expects a tensor with the shape:

``` text
[batch_size, 3, 48, 48]
```

For a batch size of 64, the notebook's sanity check produced:

``` text
torch.Size([64, 3, 48, 48])
```

### Training transformations

The training pipeline applies:

``` python
train_transform = transforms.Compose([
    transforms.Lambda(lambda image: image.convert("RGB")),
    transforms.Resize((48, 48)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    ),
])
```

  -----------------------------------------------------------------------------
  Transformation                Meaning                 Why it is used
  ----------------------------- ----------------------- -----------------------
  `convert("RGB")`              Converts image to three Keeps model input
                                channels                channels consistent

  `Resize((48, 48))`            Resizes image to 48 ×   Matches the model input
                                48                      size

  `RandomHorizontalFlip(0.5)`   Flips an image          Adds left-right
                                horizontally with 50%   variation
                                probability             

  `RandomRotation(10)`          Randomly rotates by up  Adds small orientation
                                to 10 degrees           variation

  `ToTensor()`                  Converts image to a     Makes image data usable
                                PyTorch tensor          by the model

  `Normalize(...)`              Scales each channel     Maps values
                                using mean 0.5 and      approximately from
                                standard deviation 0.5  `[0, 1]` to `[-1, 1]`
  -----------------------------------------------------------------------------

### Validation and test transformations

Validation and test images use the same deterministic preprocessing, but
**do not** use random flipping or rotation:

``` python
eval_transform = transforms.Compose([
    transforms.Lambda(lambda image: image.convert("RGB")),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    ),
])
```

This is important because validation and test results should not change
randomly due to training augmentation.

### Why augmentation is only applied to training data

Augmentation creates slightly modified training examples. It can help
the model become less dependent on the exact position or orientation of
a face.

Validation and test data should represent a stable evaluation process.
Applying random augmentation to those sets would make comparisons
between runs harder.

------------------------------------------------------------------------

## 9. Class imbalance and class weights

The dataset is not evenly distributed. For example, the training subset
contains 6,493 happy images but only 392 disgust images.

If the model is trained without considering imbalance, it may favour
classes that appear more frequently. The notebook calculates a weight
for each class:

``` python
weights = len(train_indices) / (num_classes * counts)
```

The weighted loss is then created using:

``` python
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

### Class weights from the recorded run

  Emotion      Training count   Calculated weight
  ---------- ---------------- -------------------
  Angry                 3,596              1.0265
  Disgust                 392              9.4162
  Fear                  3,687              1.0011
  Happy                 6,493              0.5685
  Neutral               4,469              0.8259
  Sad                   4,347              0.8491
  Surprise              2,854              1.2933

### How should these weights be understood?

-   A larger weight makes mistakes on that class contribute more to the
    loss.
-   A smaller weight reduces that class's relative contribution.
-   `disgust` receives a high weight because it has far fewer training
    examples.
-   `happy` receives a lower weight because it has many training
    examples.

Class weighting does **not** create additional images. It changes how
strongly errors from different classes influence the training objective.

A high class weight also does not guarantee high precision or recall for
that class. The final per-class metrics must still be inspected.

------------------------------------------------------------------------

## 10. CNN architecture

The notebook defines a custom PyTorch model named `EmotionCNN`.

A **Convolutional Neural Network (CNN)** is a neural network designed to
learn spatial patterns in images. Early convolution layers can learn
simple visual patterns such as edges and textures. Deeper layers can
combine these patterns into more complex facial features.

### Architecture summary

  -----------------------------------------------------------------------
  Stage                   Operation               Output channels / size
  ----------------------- ----------------------- -----------------------
  Input                   RGB image               `3 × 48 × 48`

  Block 1                 Two `3×3` convolutions, `32 × 24 × 24`
                          BatchNorm, ReLU,        
                          MaxPool, Dropout 0.20   

  Block 2                 Two `3×3` convolutions, `64 × 12 × 12`
                          BatchNorm, ReLU,        
                          MaxPool, Dropout 0.25   

  Block 3                 Two `3×3` convolutions, `128 × 6 × 6`
                          BatchNorm, ReLU,        
                          MaxPool, Dropout 0.30   

  Block 4                 One `3×3` convolution,  `192 × 6 × 6`
                          BatchNorm, ReLU         

  Pooling                 Adaptive average        `192 × 1 × 1`
                          pooling                 

  Classifier              Flatten → Linear 192 to 7 output scores
                          128 → ReLU → Dropout    
                          0.40 → Linear 128 to 7  
  -----------------------------------------------------------------------

### Important layers explained

**Convolution (`Conv2d`)**\
Applies learnable filters to an image or feature map. The filters learn
patterns from the training examples.

**Batch Normalization (`BatchNorm2d`)**\
Normalizes intermediate activations during training and maintains
running statistics for evaluation. It can help make optimization more
stable.

**ReLU (`ReLU`)**\
Adds non-linearity by replacing negative values with zero. This allows
the network to learn more complex functions.

**Max Pooling (`MaxPool2d`)**\
Reduces the spatial dimensions of feature maps. In this model, each of
the first three blocks halves height and width.

**Dropout (`Dropout2d` / `Dropout`)**\
Randomly drops activations during training. It is a regularization
technique intended to reduce over-reliance on particular features.

**Adaptive Average Pooling (`AdaptiveAvgPool2d`)**\
Converts the final feature map to a fixed `1 × 1` spatial size,
regardless of the incoming spatial dimensions.

**Linear layer (`Linear`)**\
Combines learned features to produce the final seven class scores.

### Why does the model output seven values?

There are seven emotion categories. The final layer therefore has seven
output units:

``` python
nn.Linear(128, num_classes)
```

The raw output values are called **logits**. They are not probabilities.
For human-readable probabilities, the notebook uses softmax during
single-image prediction.

------------------------------------------------------------------------

## 11. Training configuration

The active training configuration in the notebook is:

  Parameter                                                        Value
  ------------------------- --------------------------------------------
  Image size                                                     48 × 48
  Batch size                                                          64
  DataLoader workers                                                   0
  Maximum epochs                                                      50
  Early-stopping patience                                             10
  Initial learning rate                                            0.001
  Optimizer                                                        AdamW
  Weight decay                                                    0.0001
  Scheduler                                            ReduceLROnPlateau
  Scheduler mode                                                   `max`
  Scheduler factor                                                   0.5
  Scheduler patience                                                   2
  Random seed                                                         42
  Loss                                         Weighted CrossEntropyLoss
  Checkpoint path             `/kaggle/working/best_emotion_rgb_cnn.pth`

### What is a batch?

A batch is a group of images processed together before an optimizer
update. With a batch size of 64, the model processes up to 64 images in
one forward pass, calculates the loss, computes gradients, and performs
an optimizer step.

The training DataLoader reported 404 batches, the validation DataLoader
45 batches, and the test DataLoader 113 batches.

### What is an epoch?

One epoch means one complete pass through all training samples.

The training subset has 25,838 images. With a batch size of 64, one
epoch contains 404 batches (the final batch can be smaller).

An epoch is **not** the same as one model update. In this notebook,
there are many optimizer updates within each epoch.

------------------------------------------------------------------------

## 12. Understanding epochs: 25 vs 50

There are two training configurations visible in the notebook:

-   An earlier 25-epoch configuration with patience 6 is left commented
    out.
-   The active configuration uses 50 maximum epochs and patience 10.

**The recorded model was trained using the active 50-epoch
configuration.** It completed all 50 epochs.

### What does `NUM_EPOCHS = 50` mean?

It means the training loop is allowed to run for up to 50 complete
passes over the training subset. It does not mean the model
automatically becomes 50% accurate or that 50 epochs guarantees a good
model.

### What if you use 25 epochs?

With 25 epochs, the model gets fewer opportunities to learn. It may
finish sooner, but it may also stop before reaching the validation
performance observed later in this run.

### What if you use 50 epochs?

With 50 epochs, the model gets more opportunities to improve. However,
more epochs do not always mean better generalisation. Training for too
long can cause overfitting, where training performance improves while
validation performance stops improving or gets worse.

### What is patience?

The active code sets:

``` python
PATIENCE = 10
```

If validation accuracy does not improve for 10 consecutive epochs, early
stopping ends training. In the recorded run, training reached epoch 50,
so the early-stopping condition did not stop it earlier.

### Which checkpoint is actually used?

The code saves a checkpoint whenever validation accuracy improves. After
training, it restores the best in-memory model state. The notebook later
loads the saved checkpoint before test evaluation.

The best validation accuracy occurred at **epoch 49 (56.91%)**, not
necessarily at the final epoch. The test result is calculated using the
saved best checkpoint.

### Practical rule

Do not select 25 or 50 epochs just because one number sounds better.
Start with a reasonable maximum, monitor training and validation curves,
use early stopping, and keep the checkpoint selected using validation
data.

------------------------------------------------------------------------

## 13. Loss function, optimizer, and scheduler

### Weighted Cross-Entropy Loss

``` python
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

Cross-entropy loss measures how far the model's predicted class scores
are from the correct labels. The class weights make mistakes on
underrepresented classes contribute more strongly.

For this multi-class setup, pass raw logits to `CrossEntropyLoss`. Do
not apply softmax before calculating this loss.

### AdamW optimizer

``` python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)
```

The optimizer updates model parameters using gradients calculated during
backpropagation.

-   `lr=1e-3` is the initial learning rate.
-   `weight_decay=1e-4` applies weight decay regularization.

### ReduceLROnPlateau scheduler

``` python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)
```

The scheduler monitors validation accuracy.

-   `mode="max"` means a larger validation accuracy is better.
-   `factor=0.5` means the learning rate is multiplied by 0.5 when the
    monitored metric plateaus.
-   `patience=2` controls how many non-improving scheduler checks are
    tolerated before reducing the learning rate.

The recorded learning rate started at `0.001`, then was reduced during
training to `0.0005`, `0.00025`, and later `0.000125`.

------------------------------------------------------------------------

## 14. How training works

Each training batch follows these steps:

1.  Load a batch of images and labels.
2.  Move both tensors to the selected device (`cuda` or `cpu`).
3.  Clear gradients from the previous optimizer step.
4.  Pass images through the CNN to get logits.
5.  Calculate weighted cross-entropy loss.
6.  Run `loss.backward()` to calculate gradients.
7.  Run `optimizer.step()` to update model parameters.
8.  Accumulate loss and correct predictions for epoch-level metrics.

The validation loop uses `model.eval()` and `torch.no_grad()`. It
calculates validation loss and accuracy but does not update model
weights.

### Best-model checkpointing

Whenever validation accuracy improves, the notebook saves:

-   Epoch number.
-   Model state dictionary.
-   Optimizer state dictionary.
-   Validation accuracy.
-   Class names.
-   Image size.
-   Number of input channels.

The checkpoint is written to:

``` text
/kaggle/working/best_emotion_rgb_cnn.pth
```

### Why save the best model instead of only the last model?

The final epoch is not guaranteed to be the best epoch. Saving the
checkpoint whenever validation accuracy improves makes it possible to
restore the best-performing validation model after training.

------------------------------------------------------------------------

## 15. Evaluation metrics explained

The notebook evaluates the selected checkpoint on the held-out test set.
It reports accuracy, precision, recall, F1-score, support, and a
confusion matrix.

### 15.1 Accuracy

Accuracy is the proportion of all predictions that are correct.

``` text
Accuracy = Correct predictions / Total predictions
```

The recorded test accuracy is **56.46%** across 7,178 test images.

Accuracy is easy to understand, but it can hide poor performance on rare
classes. That is why the classification report is also important.

### 15.2 Precision

Precision answers:

> When the model predicts a particular emotion, how often is that
> prediction correct?

``` text
Precision = True Positives / (True Positives + False Positives)
```

Example: if the model predicts `happy` 100 times and 85 of those
predictions are actually happy, precision is 85%.

High precision means the model makes fewer false-positive predictions
for that class.

### 15.3 Recall

Recall answers:

> Of all the actual images belonging to a particular emotion, how many
> did the model correctly identify?

``` text
Recall = True Positives / (True Positives + False Negatives)
```

Example: if there are 100 actual happy images and the model correctly
finds 80, recall is 80%.

High recall means the model misses fewer actual examples of that class.

### 15.4 F1-score

F1-score combines precision and recall using their harmonic mean:

``` text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1 is useful when both false positives and false negatives matter. A
class can have high precision but low recall, or the reverse; F1 helps
summarize the balance.

### 15.5 Support

Support is the number of actual test examples belonging to a class.

For example, the test set contains 1,774 happy images and 111 disgust
images. Support is important because a metric calculated from a small
number of examples can be less stable.

### 15.6 Macro average

Macro average calculates a metric separately for every class and then
takes the unweighted mean.

Each emotion contributes equally, regardless of how many examples it
has.

This is useful for checking whether the model performs reasonably across
all seven classes, including minority classes.

### 15.7 Weighted average

Weighted average calculates the metric for each class and averages them
using class support as weights.

Classes with more test examples contribute more to the final result.
This can make the weighted score look better than the macro score when
performance is strong on common classes but weak on rare classes.

### Which metric should you look at?

Do not judge this model using accuracy alone.

-   Use **accuracy** for an overall summary.
-   Use **precision** when false-positive predictions are a concern.
-   Use **recall** when missing examples of a class is a concern.
-   Use **F1-score** to balance precision and recall.
-   Use **macro average** to give every emotion equal importance.
-   Use **weighted average** to summarize performance in proportion to
    the test-set class counts.
-   Use the **confusion matrix** to see which emotions are being
    confused.

------------------------------------------------------------------------

## 16. Recorded results

The following results are copied from the output saved in the uploaded
notebook.

### Overall results

  Metric                              Recorded value
  --------------------------------- ----------------
  Best validation accuracy                    56.91%
  Best validation epoch                           49
  Test accuracy                               56.46%
  Test images                                  7,178
  Epochs completed                                50
  Final epoch training accuracy               55.36%
  Final epoch validation accuracy             56.64%

The final epoch's validation accuracy is 56.64%, while the best
validation accuracy was 56.91% at epoch 49. The test evaluation uses the
best saved checkpoint.

### Test classification report

  Emotion                  Precision     Recall   F1-score     Support
  ---------------------- ----------- ---------- ---------- -----------
  Angry                         0.49       0.38       0.43         958
  Disgust                       0.25       0.74       0.37         111
  Fear                          0.35       0.12       0.18       1,024
  Happy                         0.85       0.81       0.83       1,774
  Neutral                       0.51       0.62       0.56       1,233
  Sad                           0.39       0.48       0.43       1,247
  Surprise                      0.67       0.84       0.74         831
  **Macro average**         **0.50**   **0.57**   **0.50**   **7,178**
  **Weighted average**      **0.56**   **0.56**   **0.55**   **7,178**

### What do these results tell us?

**Happy** is the strongest class in this run: precision 0.85, recall
0.81, and F1-score 0.83.

**Surprise** also performs comparatively well, with recall 0.84 and
F1-score 0.74.

**Fear** is the weakest class by F1-score at 0.18. Its recall is 0.12,
meaning the model correctly identifies only a small fraction of actual
fear examples.

**Disgust** has recall 0.74 but precision 0.25. This means the model
finds many of the actual disgust examples, but many images it labels as
disgust are not actually disgust. Its test support is only 111, so
interpret the result with that small sample count in mind.

The macro F1-score (0.50) is lower than the weighted F1-score (0.55).
This indicates that performance is not uniform across the seven classes
and that more frequent classes contribute more strongly to the weighted
result.

### Honest interpretation

The model demonstrates that the full training and evaluation pipeline
runs and learns useful patterns, but the recorded performance is not
equally strong for every emotion. It should be presented as an
experimental academic/deep-learning project, not as a production-ready
emotion detector.

------------------------------------------------------------------------

## 17. Understanding the confusion matrix

A confusion matrix compares actual labels with predicted labels.

In the notebook, it is created using:

``` python
cm = confusion_matrix(
    all_true_labels,
    all_predictions,
    labels=list(range(num_classes))
)
```

and displayed with:

``` python
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)
```

### How to read it

-   **Rows** represent the actual emotion.
-   **Columns** represent the emotion predicted by the model.
-   A cell tells you how many examples of the row's actual class were
    predicted as the column's class.
-   The diagonal from top-left to bottom-right contains correct
    predictions.
-   Off-diagonal cells contain incorrect predictions.

For example, the cell at the intersection of the `fear` row and `sad`
column represents actual fear images predicted as sad.

### What does a dark diagonal mean?

A strong diagonal generally means many examples are being classified
correctly. Large off-diagonal values reveal class pairs that the model
often confuses.

### How to inspect it properly

1.  Find a row for one actual emotion.
2.  Look at its diagonal cell to see correct predictions for that
    emotion.
3.  Compare the other cells in the same row.
4.  Identify which incorrect predicted class has the largest count.
5.  Repeat for each emotion.
6.  Compare these observations with that class's precision, recall, and
    F1-score.

The notebook output includes a plotted confusion matrix, but the saved
text output does not include the numeric matrix values. Therefore, this
README explains how to interpret the matrix without inventing specific
cell counts.

------------------------------------------------------------------------

## 18. Predicting an image

The notebook includes a cell that selects a random item from the
held-out test dataset and predicts its emotion.

The basic prediction flow is:

``` python
model.eval()

with torch.no_grad():
    logits = model(image_tensor.unsqueeze(0).to(device))
    probabilities = torch.softmax(logits, dim=1)[0]
    predicted_label = int(probabilities.argmax())
    confidence = float(probabilities[predicted_label])
```

### What happens here?

1.  `model.eval()` switches the model to evaluation mode. This is
    important for layers such as BatchNorm and Dropout.
2.  `torch.no_grad()` disables gradient tracking because inference does
    not need backpropagation.
3.  `unsqueeze(0)` adds a batch dimension. A single image changes from
    `[3, 48, 48]` to `[1, 3, 48, 48]`.
4.  The model returns seven logits.
5.  `softmax` converts the logits into values that sum to 1.
6.  `argmax` selects the index with the highest probability.
7.  The index is mapped to the emotion name using `class_names`.

### Example from the saved notebook output

``` text
Actual emotion   : fear
Predicted emotion: sad
Confidence       : 30.29%
```

This is an example of a prediction made by the recorded notebook run. It
is not evidence that every image will receive the same result.

### What does confidence mean?

The displayed confidence is the softmax probability assigned to the
predicted class. It is **not automatically a calibrated probability that
the prediction is correct**. Neural networks can be overconfident or
underconfident. Calibration would need to be evaluated separately.

------------------------------------------------------------------------

## 19. Using a colour photograph

The final optional notebook section accepts a path to an external image:

``` python
COLOR_IMAGE_PATH = ""
```

Set this variable to the location of a real image file available to the
notebook, for example:

``` python
COLOR_IMAGE_PATH = "/kaggle/input/my-photos/person.jpg"
```

The optional helper function `prepare_rgb_face()`:

1.  Opens the image using PIL.
2.  Converts it to RGB.
3.  Optionally attempts to use MTCNN from `facenet-pytorch` to detect
    faces.
4.  Selects the highest-confidence detected face if one is found.
5.  Adds a small crop margin.
6.  Applies the same evaluation transformation used by the model.
7.  Returns a tensor ready for prediction.

### Is MTCNN required?

No. MTCNN is optional and is used only in the external-image inference
section. The FER-2013 training images are already face-cropped, so MTCNN
is not required to train this model.

If `facenet-pytorch` is not installed, or face detection fails, the
notebook falls back to using the full image. For a reliable prediction,
provide a clear, front-facing, close-up face image. A full photograph
may contain too much background if face detection does not run.

### Important RGB limitation

Although this prediction pipeline accepts a colour photograph, the
training dataset is grayscale. The model has not learned colour-specific
facial-expression features. For a genuinely colour-trained model, use a
labelled colour facial-expression dataset and train or fine-tune the
model using a compatible preprocessing pipeline.

------------------------------------------------------------------------

## 20. Model checkpoint

The notebook saves the best checkpoint at:

``` text
/kaggle/working/best_emotion_rgb_cnn.pth
```

In Kaggle, open the notebook's **Output** panel after training and
download the checkpoint.

### What is a `.pth` file?

A `.pth` file is commonly used to store PyTorch model data. In this
project, the saved file contains a checkpoint dictionary rather than
only a bare model state dictionary.

### Loading the checkpoint

The notebook uses:

``` python
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

To load it in a separate Python script, you must first define the same
`EmotionCNN` architecture and use the matching class order and
preprocessing.

Example:

``` python
import torch

# EmotionCNN must be defined exactly as in the notebook.
class_names = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmotionCNN(num_classes=len(class_names)).to(device)

checkpoint = torch.load(
    "best_emotion_rgb_cnn.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded checkpoint from epoch:", checkpoint["epoch"])
print("Saved validation accuracy:", checkpoint["val_accuracy"])
```

The checkpoint stores weights and useful metadata, but it does not
automatically include the Python class definition for `EmotionCNN`. Keep
the architecture code with the project.

**Security note:** Only load PyTorch checkpoint files from sources you
trust. Model checkpoint formats can contain serialized data, and loading
untrusted files can be unsafe.

------------------------------------------------------------------------

## 21. How to run the notebook on Kaggle

The simplest way to reproduce the recorded workflow is to run the
notebook in Kaggle.

1.  Open the Kaggle notebook associated with this project.
2.  Ensure the FER-2013 dataset is attached.
3.  Confirm that the attached dataset contains `train/` and `test/`
    folders with the seven emotion subfolders.
4.  Open notebook settings.
5.  Select a GPU accelerator if one is available.
6.  Run the notebook from the first cell to the last cell.
7.  Check the printed device information. The recorded run used a Tesla
    T4 GPU.
8.  Allow the training cell to finish. The recorded run completed 50
    epochs.
9.  Check the test accuracy and classification report.
10. Open the Output panel and download `best_emotion_rgb_cnn.pth`.

### If Kaggle reports that the dataset path does not exist

The notebook first checks the configured path and then searches under
`/kaggle/input` for a directory containing both `train/` and `test/`. If
it still fails, verify that the dataset is attached and that its
directory structure matches the expected format.

### If GPU is not available

The notebook automatically selects CPU when CUDA is unavailable.
Training may be substantially slower. Check the printed `Device:` and
`GPU:` lines rather than assuming that a GPU is being used.

------------------------------------------------------------------------

## 22. Run locally

The notebook was prepared for Kaggle paths and a Kaggle GPU environment.
It can be adapted for local execution, but the dataset path and
checkpoint path must be changed.

### Requirements

The notebook uses these Python packages:

``` text
torch
torchvision
numpy
matplotlib
Pillow
scikit-learn
jupyter
```

The optional external face-cropping section uses:

``` text
facenet-pytorch
```

Install compatible PyTorch and Torchvision builds for your operating
system and hardware by following the official PyTorch installation
instructions. CUDA support depends on your GPU, driver, and installed
PyTorch build.

### Create a virtual environment

macOS / Linux:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the notebook dependencies:

``` bash
python -m pip install --upgrade pip
pip install numpy matplotlib pillow scikit-learn jupyter
```

Install the correct PyTorch and Torchvision build for your machine using
the official PyTorch installation selector.

Start Jupyter:

``` bash
jupyter notebook
```

### Update local paths

Change the Kaggle dataset path:

``` python
DATASET_DIR = Path("/kaggle/input/datasets/msambare/fer2013")
```

to the path where the local `fer2013/` directory is stored, for example:

``` python
DATASET_DIR = Path("./data/fer2013")
```

Also change the checkpoint path:

``` python
CHECKPOINT_PATH = "./best_emotion_rgb_cnn.pth"
```

The local directory must preserve the expected `train/` and `test/`
class-folder structure.

------------------------------------------------------------------------

## 23. Repository structure

A clean GitHub repository for this project can use the following
structure:

``` text
fer2013-emotion-recognition/
│
├── README.md
│
├── notebooks/
│   └── emotion-classifier-by-pytorch.ipynb
│
├── models/
│   └── .gitkeep
│
├── results/
│   └── .gitkeep
│
├── requirements.txt
│
├── .gitignore
│
└── LICENSE
```

### What belongs in each folder?

  -----------------------------------------------------------------------
  File/folder                         Purpose
  ----------------------------------- -----------------------------------
  `README.md`                         Project explanation, setup,
                                      results, and usage

  `notebooks/`                        The main Jupyter notebook

  `models/`                           Optional trained model checkpoint

  `results/`                          Optional plots or exported
                                      evaluation results

  `requirements.txt`                  Python package dependencies

  `.gitignore`                        Prevents temporary and large files
                                      from being committed

  `LICENSE`                           Defines how others may use and
                                      distribute the project
  -----------------------------------------------------------------------

### Should the dataset be uploaded to GitHub?

Usually, no. The dataset is large and may have separate terms of use.
Keep it outside the Git repository and explain how to obtain or attach
it. Do not upload the full FER-2013 dataset unless you have confirmed
that redistribution is permitted.

### Should the `.pth` checkpoint be uploaded?

Only if you want to distribute the trained model and the file size is
suitable for GitHub. Model checkpoints can be large. If the checkpoint
is too large, use an appropriate model-artifact hosting option and
document how to obtain it. Do not commit large checkpoints accidentally.

------------------------------------------------------------------------

## 24. GitHub upload instructions

### Step 1: Create a repository

On GitHub, create a new repository. A clear name for this project is:

``` text
fer2013-emotion-recognition-pytorch
```

Suggested short description:

``` text
Seven-class facial expression classification using a custom PyTorch CNN and the FER-2013 dataset.
```

### Step 2: Prepare your local project folder

Create the project directory and put the notebook and README inside it:

``` text
fer2013-emotion-recognition-pytorch/
├── README.md
└── notebooks/
    └── emotion-classifier-by-pytorch.ipynb
```

Use a descriptive notebook filename rather than a temporary download
filename.

### Step 3: Open the terminal in the project directory

``` bash
cd path/to/fer2013-emotion-recognition-pytorch
```

### Step 4: Initialize Git

``` bash
git init
git branch -M main
```

### Step 5: Add and commit files

``` bash
git add README.md notebooks/
git status
git commit -m "Add FER-2013 emotion recognition project"
```

Check `git status` before committing. Make sure you are not adding the
dataset, private files, environment folders, or an oversized checkpoint
unintentionally.

### Step 6: Connect the GitHub repository

Copy the repository URL from your own GitHub page and run:

``` bash
git remote add origin YOUR_GITHUB_REPOSITORY_URL
```

Then push:

``` bash
git push -u origin main
```

Replace the placeholder with your actual repository URL. Do not paste a
made-up URL.

### Useful Git commands

``` bash
git status
git add .
git commit -m "Update project documentation"
git pull origin main
git push origin main
```

If you edit the README later, save the file and run:

``` bash
git add README.md
git commit -m "Improve README documentation"
git push
```

------------------------------------------------------------------------

## 25. Troubleshooting

### Dataset directory not found

**Possible cause:** The dataset is not attached, or the folder path is
different.

**What to check:** - Confirm that the Kaggle dataset is attached. -
Confirm that `train/` and `test/` exist. - Confirm that each split
contains the seven emotion folders. - Update `DATASET_DIR` if running
locally.

### Train and test class mappings do not match

**Possible cause:** A class folder is missing or class-folder names
differ between the two splits.

**What to check:** Compare the folder names in `train/` and `test/`.
They should contain the same seven classes.

### CUDA is not detected

**Possible cause:** The runtime is using CPU, the GPU accelerator is
disabled, or the installed PyTorch build does not support the available
CUDA setup.

**What to check:**

``` python
print(torch.cuda.is_available())
print(torch.__version__)
```

On Kaggle, check notebook settings and select an available GPU
accelerator. On a local computer, install the PyTorch build appropriate
for the hardware.

### Training is slow

**Possible cause:** CPU execution, limited GPU resources, data loading
overhead, or other processes using the machine.

**What to check:** - Print and verify the selected `device`. - Check GPU
availability and utilization in the runtime. - Avoid running multiple
heavy training jobs simultaneously. - Monitor memory usage. - Do not
assume that selecting a GPU in the notebook interface means the active
PyTorch process is using it; verify with `torch.cuda.is_available()` and
the printed device.

The recorded notebook used `NUM_WORKERS = 0` and `pin_memory = False`.
These settings are conservative and can be revisited after confirming
that the basic pipeline works.

### Out-of-memory error

**Possible cause:** The batch size or model workload exceeds available
memory.

**Possible adjustments:** Reduce `BATCH_SIZE` (for example, from 64 to
32 or 16), restart the runtime if memory is occupied by old processes,
and rerun the notebook from the beginning. A smaller batch changes the
training configuration, so record the new settings and results.

### Checkpoint file not found

**Possible cause:** The training cell did not finish successfully, or
the path is different.

**What to check:** - Confirm that training completed. - Confirm that the
checkpoint was saved to the printed path. - In Kaggle, inspect the
notebook Output panel. - If running locally, use a local writable path.

### `facenet-pytorch` import error

MTCNN is optional. The core FER-2013 training and evaluation pipeline
does not require it. Install `facenet-pytorch` only if you want to use
the optional automatic face-cropping feature.

------------------------------------------------------------------------

## 26. Limitations and responsible use

This is an experimental facial-expression classification project. It
should not be treated as a reliable way to determine a person's internal
emotional state.

### Technical limitations

1.  **Moderate overall test accuracy:** The recorded test accuracy is
    56.46%.
2.  **Uneven class performance:** Fear has an F1-score of 0.18, while
    happy has an F1-score of 0.83.
3.  **Class imbalance:** Disgust has only 392 training examples and 111
    test examples in the recorded split.
4.  **Grayscale training data:** The model does not learn
    colour-specific information from FER-2013.
5.  **Domain shift:** Results on FER-2013 do not guarantee similar
    results on webcam images, mobile photos, different lighting, or
    other datasets.
6.  **Face crop sensitivity:** Poor framing, occlusion, blur, pose, and
    low resolution can affect predictions.
7.  **Confidence is not calibration:** Softmax confidence should not be
    interpreted as a guaranteed probability of correctness.
8.  **Expression is not a definitive emotion measurement:** A facial
    expression does not reliably reveal a person's actual internal
    emotional state.

### Responsible use

-   Do not use this model to make hiring, education, medical, legal,
    policing, insurance, or other high-impact decisions.
-   Do not treat a predicted label as proof of a person's feelings,
    intentions, personality, honesty, or mental state.
-   Obtain appropriate consent before processing identifiable face
    images.
-   Handle face images and model outputs as sensitive personal data.
-   Explain the model's limitations whenever showing predictions to
    other people.

------------------------------------------------------------------------

## 27. Future improvements

The following are possible next steps. They are **proposals**, not
features already completed in the uploaded notebook.

### Model improvements

-   Compare the custom CNN with transfer-learning models such as ResNet
    or EfficientNet.
-   Experiment with deeper or residual CNN architectures.
-   Tune dropout, weight decay, learning rate, batch size, and
    augmentation.
-   Test label smoothing or focal loss as alternatives, with careful
    validation.
-   Use learning-rate warm-up or other scheduling strategies.
-   Evaluate model calibration rather than relying only on softmax
    confidence.

### Data improvements

-   Inspect misclassified images and possible ambiguous labels.
-   Evaluate performance across lighting, pose, occlusion, and image
    quality conditions.
-   Add a genuinely labelled colour facial-expression dataset if
    colour-image training is a goal.
-   Consider carefully designed sampling or augmentation methods for
    minority classes.
-   Check dataset licensing and permitted use before combining datasets.

### Evaluation improvements

-   Save the numeric confusion matrix and per-class metrics to CSV.
-   Compare multiple random seeds.
-   Report confidence intervals where appropriate.
-   Keep the test set untouched during model selection.
-   Track experiments so changes can be compared fairly.

### Application improvements

-   Build a small inference application using the saved checkpoint.
-   Add image upload and prediction display.
-   Add webcam inference only with clear consent and privacy controls.
-   Provide a clear explanation that the output is a model prediction,
    not a reliable measurement of a person's emotional state.

------------------------------------------------------------------------

## 28. Learning outcomes

This project demonstrates practical work with:

-   Image classification using deep learning.
-   PyTorch tensors, datasets, DataLoaders, and neural-network modules.
-   CNN building blocks: convolution, pooling, BatchNorm, ReLU, and
    Dropout.
-   Image preprocessing and data augmentation.
-   Stratified train/validation splitting.
-   Class imbalance and weighted loss.
-   Training loops and backpropagation.
-   AdamW optimization and learning-rate scheduling.
-   Early stopping and checkpoint saving.
-   Accuracy, precision, recall, F1-score, support, and confusion
    matrices.
-   Single-image inference and softmax outputs.
-   GPU selection and Kaggle notebook workflows.

------------------------------------------------------------------------

## 29. References

-   FER-2013 dataset: use the dataset page attached to the Kaggle
    notebook and follow its usage terms.
-   PyTorch documentation: https://pytorch.org/docs/stable/
-   Torchvision documentation: https://pytorch.org/vision/stable/
-   Scikit-learn documentation: https://scikit-learn.org/stable/
-   Kaggle Notebooks: https://www.kaggle.com/docs/notebooks

------------------------------------------------------------------------

## Final note

The reported metrics in this README come from the uploaded notebook's
saved outputs. The project completed 50 training epochs on a Tesla T4
GPU, achieved 56.91% best validation accuracy, and recorded 56.46% test
accuracy on 7,178 test images.

When you rerun the notebook, results may differ because of software
versions, hardware, random operations, dataset changes, and training
conditions. Update this README whenever you publish a new experiment so
that the repository always reports the actual configuration and measured
results.
