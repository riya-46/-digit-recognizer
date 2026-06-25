# DigitVision - Handwritten Digit Recognition with CNN

DigitVision is a deep learning project that recognizes handwritten digits from 0 to 9. It uses a custom Convolutional Neural Network (CNN) trained on the MNIST dataset and provides an interactive Streamlit web app where users can either draw a digit or upload an image.

The project covers the complete machine learning workflow: data loading, preprocessing, model training, validation, testing, model saving, model loading, image inference, and UI deployment.

🔗 Live Demo: https://digitrecognize.streamlit.app/

---

## 1. Project Goal

The goal of this project is to build an end-to-end handwritten digit recognizer.

The application should:

- Learn digit patterns from the MNIST dataset.
- Predict one handwritten digit at a time.
- Support freehand drawing through a canvas.
- Support image upload through PNG/JPG/JPEG files.
- Show the predicted digit with confidence.
- Show probability scores for all digits from 0 to 9.
- Provide a simple, professional, mobile-responsive UI.

---

## 2. What Is MNIST?

MNIST is a standard handwritten digit dataset used for computer vision learning and benchmarking.

It contains grayscale images of handwritten digits:

- 60,000 training images
- 10,000 test images
- Each image is 28 x 28 pixels
- Each image belongs to one class: 0, 1, 2, 3, 4, 5, 6, 7, 8, or 9

MNIST images are simple, but real user input can be different. A user may draw a digit too large, too small, shifted, rotated, or with different stroke thickness. That is why this project includes data augmentation and input preprocessing.

---

## 3. Tech Stack

| Area | Tool |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Dataset utilities | Torchvision |
| Image processing | Pillow |
| Web app | Streamlit |
| Drawing canvas | streamlit-drawable-canvas |
| Numerical processing | NumPy |
| Model file | mnist_cnn.pth |

---

## 4. Project Structure

```text
MNIST_CNN/
├── app.py              # Streamlit app for drawing, upload, and prediction
├── train_mnist.py      # Training script for the CNN model
├── mnist_cnn.pth       # Saved trained model weights
├── requirements.txt    # Python dependencies
├── data/               # MNIST dataset downloaded by torchvision
├── gpu_test.py         # GPU availability test
├── test_torch.py       # PyTorch installation test
└── README.md           # Project documentation
```

---

## 5. How the Project Works

At a high level, the workflow is:

1. Load MNIST dataset.
2. Apply preprocessing and augmentation.
3. Train a CNN model.
4. Save the best model weights to `mnist_cnn.pth`.
5. Load the saved model in `app.py`.
6. Accept user input from canvas or uploaded image.
7. Convert input image into the same format expected by MNIST.
8. Run model inference.
9. Display prediction, confidence, and class probabilities.

---

## 6. Data Preprocessing

The CNN expects images in this format:

- Grayscale
- 28 x 28 pixels
- Normalized using MNIST mean and standard deviation

The transform used for inference is:

```python
transforms.Resize((28, 28))
transforms.ToTensor()
transforms.Normalize((0.1307,), (0.3081,))
```

This makes uploaded or drawn images compatible with the training data format.

---

## 7. Data Augmentation

Real handwritten input is not always perfectly centered like MNIST. To make the model more robust, the training script applies augmentation to the training data.

Augmentations used:

- Random rotation up to 15 degrees
- Random translation up to 15%
- Random scale between 85% and 115%

This helps the model learn digits even when they are slightly shifted, rotated, or resized.

Validation and test data are not augmented. They remain clean so evaluation stays honest.

---

## 8. Model Architecture

The project uses a custom CNN architecture.

```text
Input: 1 x 28 x 28

Block 1:
  Conv2D(1 -> 32, kernel=3, padding=1)
  BatchNorm2D(32)
  ReLU
  Conv2D(32 -> 32, kernel=3, padding=1)
  BatchNorm2D(32)
  ReLU
  MaxPool2D(2)
  Dropout2D(0.25)

Block 2:
  Conv2D(32 -> 64, kernel=3, padding=1)
  BatchNorm2D(64)
  ReLU
  Conv2D(64 -> 64, kernel=3, padding=1)
  BatchNorm2D(64)
  ReLU
  MaxPool2D(2)
  Dropout2D(0.25)

Classifier:
  Flatten
  Linear(64 * 7 * 7 -> 256)
  BatchNorm1D(256)
  ReLU
  Dropout(0.5)
  Linear(256 -> 10)
```

The final output has 10 values, one for each digit class.

---

## 9. Why CNN Is Used

A CNN is suitable for image classification because it can learn visual patterns such as:

- Curves
- Corners
- Stroke direction
- Loops
- Digit-specific shapes

For example:

- 0 usually has a closed loop.
- 1 is mostly vertical.
- 8 has two loop-like regions.
- 4 often has sharp intersections.

Convolution layers detect local patterns, pooling layers reduce spatial size, and fully connected layers perform final classification.

---

## 10. Training Configuration

Training settings used in `train_mnist.py`:

| Setting | Value |
|---|---|
| Batch size | 128 |
| Epochs | 20 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 1e-4 |
| Loss function | CrossEntropyLoss with label smoothing |
| LR scheduler | ReduceLROnPlateau |
| Early stopping patience | 5 |
| DataLoader workers | 0 |

`num_workers=0` is used for better Windows compatibility.

---

## 11. Train, Validation, and Test Split

The original MNIST training set has 60,000 images.

This project splits it into:

- 48,000 training images
- 12,000 validation images
- 10,000 test images

Training data is used to update model weights.

Validation data is used to monitor performance during training and save the best model.

Test data is used at the end to estimate final model performance.

---

## 12. Model Saving

During training, the script tracks validation loss.

Whenever validation loss improves, the model weights are saved:

```python
torch.save(model.state_dict(), "mnist_cnn.pth")
```

This means the final saved model is the best model found during training, not necessarily the model from the last epoch.

---

## 13. Inference Pipeline

The Streamlit app loads the trained model:

```python
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()
```

For prediction:

1. User draws or uploads an image.
2. Image is converted to grayscale.
3. Uploaded images are auto-inverted if the background is light.
4. Image is resized to 28 x 28.
5. Image is normalized.
6. Tensor is passed through the CNN.
7. Softmax converts logits into probabilities.
8. Highest probability class is selected as the prediction.

---

## 14. Canvas Input

The draw tab uses `streamlit-drawable-canvas`.

Canvas settings:

- Canvas size: 320 x 320
- Background: black
- Stroke color: white
- Stroke width: 18
- Drawing mode: freedraw

The black background and white digit are used because MNIST digits are represented as bright strokes on a dark background.

---

## 15. Upload Input

The upload tab accepts:

- PNG
- JPG
- JPEG

Uploaded image handling:

- The original image is used for prediction.
- A square 320 x 320 preview is generated for UI consistency.
- The preview size matches the drawing canvas size.
- If the uploaded image has a light background, it is inverted before prediction.

This keeps both input modes visually consistent.

---

## 16. User Interface

The UI is built with Streamlit and custom CSS.

Important UI improvements:

- Clean professional theme
- Mobile responsive layout
- Centered drawing canvas
- Upload preview matching canvas size
- Separate tabs for draw and upload
- Probability bars for all digits
- Model information card
- Predict and reset buttons
- Auto-scroll anchors for prediction results

The app is designed to be simple enough for demos and polished enough for a portfolio project.

---

## 17. Files Explained

### `train_mnist.py`

This file handles:

- Dataset download
- Train/validation split
- Data augmentation
- CNN definition
- Training loop
- Validation loop
- Learning rate scheduling
- Early stopping
- Model checkpoint saving
- Final test accuracy calculation

Run it when you want to retrain the model.

### `app.py`

This file handles:

- Streamlit page setup
- Custom UI styling
- CNN definition for inference
- Model loading
- Image preprocessing
- Canvas input
- Upload input
- Prediction rendering
- Confidence display
- Probability visualization

Run it when you want to use the trained model in a browser.

### `requirements.txt`

This file lists required dependencies:

```text
streamlit
torch
torchvision
Pillow
streamlit-drawable-canvas
numpy
```

---

## 18. How to Run the Project

Open PowerShell in the project folder:

```powershell
cd "C:\Users\LENOVO\AI_ML_Projects\MNIST_CNN"
```

Activate the virtual environment:

```powershell
.\venv\Scripts\activate
```

Install dependencies if needed:

```powershell
pip install -r requirements.txt
```

Run the Streamlit app:

```powershell
streamlit run app.py
```

Open this URL in the browser:

```text
http://localhost:8501
```

---

## 19. How to Train the Model Again

Activate the virtual environment first:

```powershell
.\venv\Scripts\activate
```

Run the training script:

```powershell
python train_mnist.py
```

After training finishes, the best model is saved as:

```text
mnist_cnn.pth
```

Then run the app again:

```powershell
streamlit run app.py
```

---

## 20. Common Issues and Fixes

### Model file not found

Make sure `mnist_cnn.pth` exists in the project root.

If it is missing, run:

```powershell
python train_mnist.py
```

### Streamlit command not found

Activate the virtual environment:

```powershell
.\venv\Scripts\activate
```

Or run Streamlit through Python:

```powershell
python -m streamlit run app.py
```

### Wrong prediction on drawn digit

Try these:

- Draw the digit large.
- Keep it centered.
- Use one clear digit only.
- Avoid very thin strokes.
- Reset and redraw if the digit is too small or shifted.

### Uploaded image prediction is poor

Use an image with:

- One digit only
- High contrast
- Minimal background clutter
- Centered digit
- Handwritten style

---

## 21. Current Limitations

- The model predicts only one digit at a time.
- It does not segment multi-digit numbers.
- Printed fonts may not always work as well as handwritten digits.
- Messy backgrounds can reduce upload accuracy.
- Very small or off-center drawings may produce wrong predictions.

---

## 22. Possible Future Improvements

- Add multi-digit recognition.
- Add image cropping and digit centering before inference.
- Add confusion matrix visualization.
- Add per-class accuracy report.
- Add user feedback collection for wrong predictions.
- Add a better custom drawing toolbar.
- Deploy the app online with model weights.

---

## 23. Summary

DigitVision is a complete CNN-based handwritten digit recognition project. It starts from MNIST data preparation, trains a regularized CNN model, saves the best checkpoint, and serves the model through a Streamlit app with drawing and upload support.

The project demonstrates practical machine learning engineering: model design, training strategy, preprocessing, inference, UI development, and user experience improvements.
