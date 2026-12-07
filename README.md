# Task 2: Train, Save and Load an MLP Model Using PyTorch

## 1. Project Overview

This project demonstrates how to build and train a Multi-Layer Perceptron (MLP) neural network using PyTorch.

The project covers:
- Loading a dataset using PyTorch Dataset and DataLoader.
- Training an MLP for 30 epochs.
- Evaluating model performance using validation accuracy.
- Saving model weights using `torch.save()`.
- Loading saved weights into a newly created model.
- Confirming identical validation accuracy before and after loading.
- Implementing a prediction function for a single input row.
- Saving and restoring a full training checkpoint.

## 2. Dataset Information

**Dataset:** Breast Cancer Wisconsin Dataset

| Description | Value |
|---|---:|
| Total samples | 569 |
| Input features | 30 |
| Output classes | 2 |
| Training samples | 455 |
| Validation samples | 114 |

The dataset contains two classes:

- `0` – Malignant
- `1` – Benign

## 3. Model Architecture

A Multi-Layer Perceptron (MLP) was implemented using PyTorch.

| Layer | Architecture |
|---|---|
| Input layer | 30 neurons |
| Hidden layer 1 | 64 neurons + ReLU |
| Hidden layer 2 | 32 neurons + ReLU |
| Output layer | 2 neurons |

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 30 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Train/validation split | 80/20 |
| Execution device | CPU |
| Feature preprocessing | Standardization |

Training and validation data were loaded using PyTorch DataLoaders.

Feature standardization statistics were calculated using the training data and applied to both training and validation datasets.

## 5. Training Results

The model was trained successfully for 30 epochs.

| Metric | Result |
|---|---:|
| Final training loss | 0.0077 |
| Validation accuracy | 96.49% |

### Model Accuracy Before and After Loading

The trained model was saved using:

```python
torch.save(model.state_dict(), "model.pt")
```

A new MLP model object was created, and the saved parameters were loaded using:

```python
loaded_model.load_state_dict(loaded_state)
loaded_model.eval()
```

The validation accuracy was calculated again.

| Evaluation | Validation Accuracy |
|---|---:|
| Before saving | 96.49% |
| After loading | 96.49% |

**Result:** Both validation accuracy values were identical.

## 6. Single-Row Prediction

A `predict(features)` function was implemented to predict the class of one new input row.

The function returns:
- Predicted class label.
- Predicted class name.
- Probability associated with the predicted class.

Example prediction from the execution:

| Output | Result |
|---|---|
| Predicted label | 1 |
| Predicted class | Benign |
| Prediction probability | 89.75% |

This is a demonstration using one validation sample and is not a medical diagnosis.

## 7. Why Save Only state_dict?

PyTorch recommends saving a model's `state_dict` because:

1. It stores the learned model parameters, including weights and biases.
2. It separates model parameters from the model architecture.
3. The model architecture can be recreated independently.
4. It makes model saving, loading, and maintenance more flexible.

Example:

```python
torch.save(model.state_dict(), "model.pt")
```

To load the saved weights:

```python
loaded_model = MLP(input_size=30, num_classes=2)

loaded_model.load_state_dict(
    torch.load("model.pt", weights_only=True)
)

loaded_model.eval()
```

## 8. Bonus Challenge: Training Checkpoint

A full training checkpoint was saved using `torch.save()`.

The checkpoint contains:

- Model state dictionary.
- Optimizer state dictionary.
- Completed training epoch.
- Training loss.
- Validation accuracy.

Checkpoint file:

`training_checkpoint.pt`

The checkpoint was successfully loaded, and training was resumed from epoch 30.

Five additional epochs were completed:

| Resumed Epoch | Training Loss | Validation Accuracy |
|---|---:|---:|
| 31 | 0.0070 | 96.49% |
| 32 | 0.0060 | 96.49% |
| 33 | 0.0055 | 96.49% |
| 34 | 0.0048 | 96.49% |
| 35 | 0.0044 | 95.61% |

The validation accuracy changed slightly during resumed training because the model continued updating its weights.

## 9. Project Structure

```text
Task2_Train_Save_Load_Model/
│
├── data/
│   └── breast_cancer.csv
│
├── screenshots/
│   └── Task2_Accuracy_Before_After_Loading.png
│
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── model.pt
└── training_checkpoint.pt
```

The screenshot should be added after capturing the before-and-after accuracy comparison.

## 10. Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn

## 11. Installation and Execution

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the project:

```powershell
python train_model.py
```

## 12. Final Project Summary

The MLP model was trained for 30 epochs and achieved **96.49% validation accuracy**.

The model was successfully saved and loaded into a new model object. Identical validation accuracy was confirmed before and after loading.

The single-row prediction function worked successfully, and the bonus full training checkpoint was saved and restored to resume training for five additional epochs.

**Task 2 completed successfully, including the bonus challenge.**

## Checkpoint Inspection

The saved training checkpoint was inspected using
`view_checkpoint.py`.

Verified checkpoint contents:

- Completed epoch: 30
- Model parameter tensors: 6
- Optimizer states: 6
- Training loss: 0.0077102
- Validation accuracy: 96.49%

Checkpoint inspection completed successfully.