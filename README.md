# MNIST Digit Classification Using PyTorch

## Overview

This project implements a handwritten digit classification model using PyTorch and the MNIST dataset. A fully connected neural network learns to classify grayscale images of handwritten digits from 0 to 9.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Matplotlib
- MNIST Dataset

## Model Architecture

The model uses a fully connected neural network with the following architecture:

| Layer | Configuration |
|---|---|
| Input | 784 features (28 × 28 image) |
| Hidden Layer 1 | 128 neurons, ReLU |
| Hidden Layer 2 | 128 neurons, ReLU |
| Output Layer | 10 neurons |

## Training Configuration

- Dataset: MNIST
- Batch size: 64
- Epochs: 5
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Cross-Entropy Loss

## Features

- Automatic GPU detection using CUDA when available
- Training and testing using PyTorch DataLoaders
- Model evaluation using classification accuracy
- Prediction of individual handwritten digits
- Visualization of test images using Matplotlib

## Installation

Clone the repository:

```bash
git clone https://github.com/amansingh027/mnist-digit-classification.git
cd mnist-digit-classification
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

The MNIST dataset will be downloaded automatically if it is not already available.

The program trains the neural network, evaluates its accuracy on the test dataset, displays a sample image, and prints the predicted digit.

## Evaluation

The model reports its classification accuracy on the MNIST test dataset after training.

The actual accuracy will depend on the training run and environment.

## Future Improvements

- Add a confusion matrix and classification report.
- Compare fully connected networks with CNN architectures.
- Save and load trained model weights.
- Build an interactive interface for digit prediction.

## Author

Aman Chauhan