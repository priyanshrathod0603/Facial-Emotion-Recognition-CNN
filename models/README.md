# Model checkpoint

The notebook defines `EmotionCNN`, a custom PyTorch CNN for seven-class FER-2013 expression classification. It accepts RGB tensors shaped `[batch, 3, 48, 48]`. The architecture has convolutional blocks with 32, 64, 128, and 192 channels, BatchNorm, ReLU, max pooling, dropout, adaptive average pooling, and a 192→128→7 classifier.

## Training configuration

The recorded run used 50 epochs, batch size 64, seed 42, weighted cross-entropy, AdamW (learning rate `1e-3`, weight decay `1e-4`), a `ReduceLROnPlateau` scheduler, and early-stopping patience 10. The checkpoint was selected by best validation accuracy: epoch 49 at 56.91%. The held-out test accuracy was 56.46% on 7,178 samples.

## Checkpoint availability

Expected filename: `best_emotion_rgb_cnn.pth`.

No checkpoint is included in this repository; it was not present during the project audit. The notebook writes the checkpoint to `/kaggle/working/best_emotion_rgb_cnn.pth`. Download it from the Kaggle notebook's Output panel after training, or rerun the training cell to create it. The repository excludes `.pth` and related weight files to avoid accidentally committing large artifacts.

The saved dictionary contains `model_state_dict`, `optimizer_state_dict`, the best epoch and validation accuracy, class names, image size, and input channel count.

## Load and use for inference

Define `EmotionCNN` exactly as in the notebook and use the same class order and evaluation preprocessing. The checkpoint does not contain the Python model class. With a trusted checkpoint:

```python
import torch
from PIL import Image
from torchvision import transforms

class_names = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise",
]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define EmotionCNN exactly as in notebooks/emotion-classifier-by-pytorch.ipynb.
model = EmotionCNN(num_classes=len(class_names)).to(device)
checkpoint = torch.load(
    "best_emotion_rgb_cnn.pth",
    map_location=device,
    weights_only=True,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

preprocess = transforms.Compose([
    transforms.Lambda(lambda image: image.convert("RGB")),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])
image = Image.open("face.jpg")
input_tensor = preprocess(image).unsqueeze(0).to(device)

with torch.no_grad():
    probabilities = torch.softmax(model(input_tensor), dim=1)[0]
    predicted_index = int(probabilities.argmax())

print(class_names[predicted_index], float(probabilities[predicted_index]))
```

The probability is a softmax score, not a calibrated probability that the prediction is correct. Only load checkpoint files from sources you trust.