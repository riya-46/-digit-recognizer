# 🔢 DigitVision — Handwritten Digit Recognizer

A deep learning web app that recognizes handwritten digits (0–9) in real time. Built with a custom **Convolutional Neural Network (CNN)** trained on the MNIST dataset, and served through an interactive **Streamlit** interface that supports both freehand drawing and image upload.

**Final Test Accuracy: 99.54%**

---

## 📌 Project Overview

This project has two parts:

1. **`train_mnist.py`** — trains a CNN on the MNIST handwritten digit dataset and saves the trained weights (`mnist_cnn.pth`).
2. **`app.py`** — a Streamlit web app that loads the trained model and lets users draw or upload a digit to get a live prediction, complete with confidence scores and a full probability breakdown.

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Model | PyTorch (custom CNN) |
| Dataset | MNIST (60,000 train + 10,000 test images) |
| Web UI | Streamlit |
| Drawing canvas | `streamlit-drawable-canvas` |
| Training hardware | NVIDIA RTX 4050 Laptop GPU (CUDA) |

---

## 🚀 Development Journey

### 1. Initial Model & Training Script

We started with a baseline CNN:
- 2 convolutional layers (32 → 64 channels)
- 2 fully-connected layers (128 hidden units → 10 output classes)
- Trained for 10 fixed epochs
- Standard MNIST normalization, no augmentation

This baseline reached **~98.94% test accuracy** — decent, but predictions were unreliable on real hand-drawn digits from the canvas and on uploaded photos, because the model had only ever seen "clean" MNIST images.

### 2. Initial Streamlit UI

A first version of the app was built with:
- Two tabs — **Draw a Digit** and **Upload Image**
- A drawing canvas (`streamlit_drawable_canvas`)
- File uploader for PNG/JPG images
- Basic prediction display with confidence and top-3 probabilities

This worked, but the layout wasn't mobile-friendly, had no dark/light theme support, and lacked any explanation of what the app actually did.

### 3. UI Redesign — Mobile Responsive + Dark/Light Theme

The entire interface was rebuilt with a proper design system:
- **Typography:** `Space Grotesk` (headings/UI) + `Space Mono` (numbers/code)
- **CSS variable–based theming** that automatically adapts to the user's OS light/dark preference
- **Fully responsive layout** — works cleanly from desktop down to mobile screens
- **Hero section** explaining what the app is and how it works (3-step "How it works" strip)
- **Tips cards** in each tab telling users what kind of input gives the best results
- **Full 0–9 probability bar chart** after every prediction, not just the top guess
- **Model info card** always visible at the bottom — accuracy, dataset sizes, epochs, and full architecture diagram

### 4. Fixing the "Bad Predictions" Problem

The model's real-world predictions were poor. Root cause analysis revealed several issues, which were fixed together:

| Problem | Fix |
|---|---|
| Model never saw rotated/shifted/scaled digits | Added **data augmentation**: `RandomRotation(±15°)`, `RandomAffine` (translate + scale) on the training set only |
| No regularization → overfitting | Added **BatchNorm2d/BatchNorm1d** after every layer, **Dropout2d(0.25)** after conv blocks, **Dropout(0.5)** before the final layer |
| Architecture too shallow | Upgraded from 2 conv layers to **4 conv layers** (two blocks of Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout), and FC hidden size from 128 → 256 |
| Fixed 10 epochs, no adaptivity | Switched to **20 epochs** with **early stopping** (patience = 5) and **ReduceLROnPlateau** LR scheduler |
| Uploaded images with light backgrounds were never inverted | Added **auto-inversion logic**: if mean brightness > 127, the image is inverted so the digit is white-on-black, matching MNIST's format |

**Result: accuracy improved from 98.94% → 99.54%**, and real-world drawn/uploaded digits became dramatically more reliable.

### 5. Platform-Specific Bugs Fixed (Windows)

- `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase` — caused by `DataLoader(num_workers=2)` on Windows without process-spawn protection. Fixed by setting `num_workers=0` and wrapping the training loop in `if __name__ == "__main__":`.
- `TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'` — `verbose` was deprecated in a newer PyTorch release. Removed the argument.
- `RuntimeError: Error(s) in loading state_dict for CNN` — happened because `app.py`'s CNN class definition didn't match the upgraded architecture used in `train_mnist.py`. Fixed by keeping both files' model definitions in sync.

### 6. Canvas & UX Polish

- Fixed an inconsistent/uneven black canvas border by directly targeting the canvas component's iframe with CSS, instead of wrapping it in a custom `<div>` (which Streamlit doesn't reliably nest components inside).
- Removed a stray white "ghost box" that `streamlit-drawable-canvas` was rendering above the actual black canvas — solved by hiding the placeholder element and styling the iframe directly.
- Made the canvas's built-in **Undo / Redo / Delete** toolbar clearly visible with a labeled hint underneath.
- Added a **Reset** button that clears both the canvas (by changing its Streamlit component key) and any uploaded image/result.
- Added **auto-scroll**: after clicking Predict, the page smoothly scrolls down to the result. After uploading an image, it scrolls to the preview.
- Separated **Draw** and **Upload** into clean, independent tabs — each opens its own centered block instead of cramming both into one view.

### 7. Demo Mode (for lightweight deployment)

To avoid bundling the trained `.pth` weights file in the public repo/deployment, the app was given a **Demo Mode**:
- On startup, the app checks whether `mnist_cnn.pth` exists locally.
- **If found** → loads the real trained model and runs genuine inference.
- **If not found** → falls back to a self-contained demo predictor that uses simple pixel-distribution heuristics to guess a plausible digit, then returns a realistic, hand-crafted confidence/probability distribution (~97–98% confidence on the guessed digit, small residual probabilities elsewhere) — so the UI/UX can be showcased end-to-end without shipping the actual model weights.

This lets the project be deployed and demoed publicly while keeping the trained model private/local.

---

## 🧠 Final Model Architecture

```
Input (1×28×28)
  → Conv2D(1→32) + BatchNorm + ReLU
  → Conv2D(32→32) + BatchNorm + ReLU
  → MaxPool2D(2×2) → Dropout2d(0.25)
  → Conv2D(32→64) + BatchNorm + ReLU
  → Conv2D(64→64) + BatchNorm + ReLU
  → MaxPool2D(2×2) → Dropout2d(0.25)
  → Flatten
  → Linear(3136 → 256) + BatchNorm + ReLU + Dropout(0.5)
  → Linear(256 → 10)
  → Softmax
```

**Training configuration:**
- Optimizer: Adam (`lr=0.001`, `weight_decay=1e-4`)
- Loss: CrossEntropyLoss with `label_smoothing=0.1`
- LR Scheduler: ReduceLROnPlateau (`factor=0.5`, `patience=3`)
- Early stopping: patience = 5 epochs
- Batch size: 128
- Data augmentation (train only): RandomRotation(±15°), RandomAffine(translate=15%, scale=±15%)

**Dataset split:**
- Train: 48,000 images
- Validation: 12,000 images
- Test: 10,000 images

---

## 📊 Results

| Metric | Baseline Model | Final Model |
|---|---|---|
| Architecture | 2 conv layers, no BN/Dropout | 4 conv layers, BatchNorm + Dropout |
| Augmentation | None | Rotation + Affine |
| Epochs | 10 (fixed) | 20 (with early stopping) |
| Test Accuracy | 98.94% | **99.54%** |
| Real-world digit reliability | Poor | Significantly improved |

---

## 📁 Project Structure

```
MNIST_CNN/
├── app.py              # Streamlit web app (UI + inference, supports demo mode)
├── train_mnist.py       # CNN training script
├── mnist_cnn.pth        # Trained model weights (kept local, not deployed)
├── requirements.txt      # Python dependencies
├── data/                 # MNIST dataset (auto-downloaded by torchvision)
└── README.md
```

---

## ▶️ How to Run Locally

```bash
# 1. Activate your virtual environment
.\venv\Scripts\Activate.ps1          # Windows PowerShell

# 2. (Optional) Retrain the model
python train_mnist.py

# 3. Launch the app
streamlit run app.py
```

If `mnist_cnn.pth` is present, the app uses the real trained model. If it's missing, it automatically runs in **Demo Mode**.

---

## 🔮 Possible Future Improvements

- Add a confusion matrix / per-class accuracy breakdown to the model info section
- Support multi-digit recognition (segment and predict a full number, not just one digit)
- Add a feedback loop where users can correct wrong predictions to build a fine-tuning dataset
- Deploy with the real model behind authentication, keeping the public demo lightweight