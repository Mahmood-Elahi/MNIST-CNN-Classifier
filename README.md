# MNIST CNN Classifier with Early Stopping


![Python](https://img.shields.io/badge/Python-3.14-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange.svg)
![Torchvision](https://img.shields.io/badge/Torchvision-0.26-red.svg)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-green.svg)
![Model](https://img.shields.io/badge/Model-CNN-purple.svg)
![Early Stopping](https://img.shields.io/badge/Early%20Stopping-Enabled-brightgreen.svg)
![Device](https://img.shields.io/badge/Device-CPU-lightgrey.svg)




This project uses a Convolutional Neural Network (CNN) built with PyTorch to classify handwritten digits from the MNIST dataset.

The main focus of this project is not only training a CNN, but also using a stronger machine learning workflow with **validation-based early stopping** and **best model checkpoint selection**. Instead of automatically using the final training epoch, the model tracks validation loss after every epoch, saves the best-performing checkpoint, and uses that selected model for final testing.

---

## Main Feature: Early Stopping and Best Model Selection

A key feature of this project is that the model does **not** blindly use the final epoch.

During training, the model tracks validation loss after every epoch. If the validation loss improves, the current model weights are saved as the best model. If validation loss does not improve for a set number of epochs, training stops early.

This helps prevent the model from continuing to memorize the training data after validation performance has stopped improving.

In this project:

```text
Maximum epochs: 15
Patience: 3
Early stopping metric: validation loss
Best model selection: lowest validation loss
```

The model stopped early because validation loss failed to improve for 3 consecutive epochs.

```text
Best epoch: 4
Training stopped at: 7
```

This means the model from epoch 4 was selected as the best checkpoint, even though training continued until epoch 7 to confirm that validation loss was no longer improving.

The final test evaluation was performed using the best validation-loss model, not the last epoch model.

---

## Why This Matters

Training accuracy can continue improving even when validation performance stops improving. This can suggest that the model is starting to memorize the training data instead of learning patterns that generalize well to unseen images.

This project monitors both training and validation performance to reduce that risk.

| Metric | Purpose |
|---|---|
| Training loss | Measures how well the model fits the training data |
| Training accuracy | Measures accuracy on data used for learning |
| Validation loss | Used to select the best model checkpoint |
| Validation accuracy | Shows performance on unseen validation data |
| Train-validation gap | Helps identify possible overfitting |
| Test accuracy | Final evaluation on completely unseen test data |

A small train-validation gap suggests that the model is generalizing well rather than simply memorizing the training set.

---

## Project Overview

The MNIST dataset contains grayscale images of handwritten digits from 0 to 9. Each image is 28 × 28 pixels and has one color channel.

This project trains a CNN to recognize which digit appears in each image. The model is trained using a dedicated training set, monitored using a validation set, and evaluated only once at the end using the test set.

The workflow includes:

- Loading the MNIST dataset
- Splitting the data into training, validation, and test sets
- Training a CNN with PyTorch
- Tracking training and validation loss
- Tracking training and validation accuracy
- Applying early stopping based on validation loss
- Saving the best model checkpoint
- Testing only after model selection is complete
- Saving visual outputs for analysis

---

## Dataset Split

The original MNIST training dataset contains 60,000 images. This project splits it into:

| Dataset | Number of Images | Purpose |
|---|---:|---|
| Training | 50,000 | Used to train the CNN and update model weights |
| Validation | 10,000 | Used to evaluate performance during training and select the best model |
| Test | 10,000 | Used only after training for final evaluation |

The test dataset is not used during training or model selection. It is only used at the end to measure final model performance on unseen data.

---

## Model Architecture

The CNN model uses the following structure:

```text
Input image: 1 × 28 × 28
↓
Conv2d layer
↓
ReLU activation
↓
MaxPool2d
↓
Conv2d layer
↓
ReLU activation
↓
MaxPool2d
↓
Flatten
↓
Fully connected layer
↓
ReLU activation
↓
Output layer with 10 classes
```

The final output layer produces 10 scores, one for each digit class from 0 to 9. The class with the highest score becomes the predicted digit.

---

## CNN Shape Flow

For a batch size of 64, the tensor shape changes like this:

```text
Input:
[64, 1, 28, 28]

After first Conv2d:
[64, 32, 28, 28]

After first MaxPool2d:
[64, 32, 14, 14]

After second Conv2d:
[64, 64, 14, 14]

After second MaxPool2d:
[64, 64, 7, 7]

After Flatten:
[64, 3136]

After Linear layer:
[64, 128]

Final output:
[64, 10]
```

Where:

```text
64 = batch size
1 = grayscale input channel
32 and 64 = learned feature maps
28, 14, 7 = image height and width at different stages
10 = digit classes from 0 to 9
```

---

## Important CNN Design Choices

### Kernel Size

The convolution layers use:

```python
kernel_size=3
```

This means each filter looks at a 3 × 3 region of the image at a time.

A 3 × 3 kernel is commonly used because it captures small local patterns while keeping computation manageable.

---

### Padding

The convolution layers use:

```python
padding=1
```

Padding adds 1 pixel around the border of the image.

With a 3 × 3 kernel and padding of 1, the image size stays the same after convolution.

Without padding:

```text
28 × 28 → 26 × 26
```

With padding:

```text
28 × 28 → 28 × 28
```

This allows the model to preserve spatial size before pooling.

---

### Stride

The pooling layers use:

```python
stride=2
```

Stride controls how far the window moves each step.

A stride of 2 means the pooling window moves 2 pixels at a time, reducing the image size by half.

---

### Max Pooling

The model uses:

```python
nn.MaxPool2d(kernel_size=2, stride=2)
```

This reduces the feature map size while keeping the strongest feature in each 2 × 2 region.

The pooling layers reduce the spatial dimensions like this:

```text
28 × 28 → 14 × 14 → 7 × 7
```

This makes the model more efficient and helps it focus on important learned features.

---

### Feature Maps

The model increases the number of learned feature maps as the image size gets smaller:

```text
1 input channel → 32 feature maps → 64 feature maps
```

This is a common CNN pattern:

```text
spatial size decreases
feature depth increases
```

The model starts with a simple grayscale image and gradually learns more abstract visual patterns.

---

## Training Logic

The training loop follows this process:

```text
Load one batch of images and labels
↓
Pass images through the CNN
↓
Generate 10 output scores per image
↓
Compare scores against correct labels using CrossEntropyLoss
↓
Calculate gradients with backpropagation
↓
Update model weights using Adam optimizer
↓
Repeat for every batch
```

During validation and testing, the model only performs prediction and evaluation. It does not update weights.

---

## Results

The model achieved strong performance on the MNIST test set.

Final performance:

| Metric | Value |
|---|---:|
| Best Validation Loss | 0.0428 |
| Best Validation Accuracy at Best Loss | 98.69% |
| Best Epoch | 4 |
| Epochs Run | 7 |
| Final Test Loss | 0.0333 |
| Final Test Accuracy | 98.99% |

The final test accuracy of **98.99%** shows that the selected model generalized well to unseen test images.

---

## What I Learned

- **CNN architecture design**: how convolution, ReLU, pooling, flattening, and linear layers work together for image classification.
- **Tensor shape tracking**: how image data changes from `[64, 1, 28, 28]` to `[64, 10]` as it moves through the model.
- **Training vs validation vs testing**: how each dataset split has a separate role in building and evaluating the model.
- **Early stopping and best model selection**: how validation loss can be used to stop training early and save the best checkpoint instead of using the final epoch.
- **Model generalization**: how to compare training and validation performance to check whether the model is learning patterns or memorizing the training data.







## Visual Outputs

The project generates visual outputs inside the `outputs/` folder.

| File | Description |
|---|---|
| `sample_mnist_images.png` | Shows sample handwritten digit images from the dataset |
| `loss_curve.png` | Shows training loss and validation loss over epochs |
| `accuracy_curve.png` | Shows training accuracy and validation accuracy over epochs |
| `test_predictions.png` | Shows example predictions on test images |
| `best_mnist_cnn_model.pth` | Saves the best validation-loss model |
| `mnist_cnn_model.pth` | Saves the selected model used for final testing |

---

## Project Structure

```text
MNIST/
│
├── main.py
├── model.py
├── train.py
├── evaluate.py
├── visualize.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── outputs/
    ├── sample_mnist_images.png
    ├── loss_curve.png
    ├── accuracy_curve.png
    ├── test_predictions.png
    ├── best_mnist_cnn_model.pth
    └── mnist_cnn_model.pth
```

---

## File Descriptions

| File | Purpose |
|---|---|
| `main.py` | Runs the full training, validation, early stopping, testing, and saving pipeline |
| `model.py` | Defines the CNN architecture |
| `train.py` | Contains the training loop where model weights are updated |
| `evaluate.py` | Contains validation and testing logic without weight updates |
| `visualize.py` | Creates sample image grids, loss curves, accuracy curves, and prediction images |
| `requirements.txt` | Lists the required Python packages |
| `README.md` | Explains the project |
| `.gitignore` | Prevents unnecessary files from being uploaded to GitHub |

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- Matplotlib
- NumPy
- Scikit-learn

---

## Notes

This project was run using CPU. A GPU is not required because MNIST is a small dataset.

The code automatically checks for CUDA and will use a GPU if one is available:

```python
torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

For larger image datasets or deeper models, GPU acceleration would be more useful. For MNIST, CPU training is sufficient.