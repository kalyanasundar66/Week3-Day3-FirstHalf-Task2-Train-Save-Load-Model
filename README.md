# Task 2: Train, Save and Load an MLP Model

## Project Overview
This project demonstrates training a Multi-Layer Perceptron (MLP)
using PyTorch, saving model weights, loading a new model, and
performing predictions.

## Dataset
- Dataset: Breast Cancer Wisconsin Dataset
- Samples: 569
- Features: 30
- Classes: 2

## Model Architecture
- Input Layer: 30 neurons
- Hidden Layer 1: 64 neurons (ReLU)
- Hidden Layer 2: 32 neurons (ReLU)
- Output Layer: 2 neurons

## Training Configuration
- Epochs: 30
- Batch Size: 32
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss
- Device: CPU

## Results
- Training Samples: 455
- Validation Samples: 114
- Validation Accuracy Before Saving: 96.49%
- Validation Accuracy After Loading: 96.49%

## Model Saving
The model weights are saved using:
torch.save(model.state_dict(), "model.pt")

A new model is created and the saved weights are restored
using load_state_dict().

## Prediction
The predict(features) function returns:
- Predicted class label
- Prediction probability

## Bonus Challenge
A full training checkpoint is saved with:
- Model state_dict
- Optimizer state_dict
- Training epoch
- Training loss
- Validation accuracy

Training was successfully resumed for five additional epochs.

## Why Save state_dict?
Saving state_dict is recommended because it stores learned
parameters separately from the model architecture. This makes
the model easier to recreate, load, and maintain.

## Technologies
- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn

## Run the Project
Install dependencies:

pip install -r requirements.txt

Run:

python train_model.py
