# ============================================================
# TASK 2: TRAIN, SAVE AND LOAD AN MLP MODEL USING PYTORCH
# ============================================================

import os
import copy
import torch
import pandas as pd

from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = "data/breast_cancer.csv"

MODEL_PATH = "model.pt"
CHECKPOINT_PATH = "training_checkpoint.pt"

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Globals used by predict()
inference_model = None
feature_mean = None
feature_std = None


# ============================================================
# STEP 1: CUSTOM DATASET
# ============================================================

class CsvDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        self.features = torch.tensor(
            self.data.drop(columns=["label"]).values,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            self.data["label"].values,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


# ============================================================
# STEP 2: CREATE MULTI-LAYER PERCEPTRON (MLP)
# ============================================================

class MLP(nn.Module):

    def __init__(self, input_size=30, num_classes=2):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# STEP 3: TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, train_loader, criterion, optimizer):

    model.train()

    total_loss = 0.0

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(features)

        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# ============================================================
# STEP 4: VALIDATION FUNCTION
# ============================================================

def evaluate_model(model, validation_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in validation_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    accuracy = 100.0 * correct / total

    return accuracy


# ============================================================
# STEP 5: PREDICTION FUNCTION FOR ONE NEW ROW
# ============================================================

def predict(features):

    if inference_model is None:
        raise RuntimeError("Load or train the model before prediction.")

    # Convert input into a tensor
    input_tensor = torch.as_tensor(
        features,
        dtype=torch.float32
    )

    # Accept either one row or a single sample
    if input_tensor.ndim == 1:
        input_tensor = input_tensor.unsqueeze(0)

    if input_tensor.shape != (1, 30):
        raise ValueError("Input must contain exactly 30 features.")

    # Apply the same standardization used during training
    input_tensor = (input_tensor - feature_mean) / feature_std

    input_tensor = input_tensor.to(device)

    inference_model.eval()

    with torch.no_grad():

        outputs = inference_model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        probability, predicted_label = torch.max(
            probabilities,
            dim=1
        )

    return predicted_label.item(), probability.item()


# ============================================================
# STEP 6: MAIN FUNCTION
# ============================================================

def main():

    global inference_model
    global feature_mean
    global feature_std

    print("=" * 65)
    print("TASK 2: TRAIN, SAVE AND LOAD AN MLP MODEL")
    print("=" * 65)

    print("\nUsing device:", device)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataset = CsvDataset(CSV_PATH)

    print("\nDataset size:", len(dataset))
    print("Number of features:", dataset.features.shape[1])
    print("Number of classes:", len(torch.unique(dataset.labels)))

    # --------------------------------------------------------
    # Split dataset into training and validation
    # --------------------------------------------------------

    train_size = int(0.8 * len(dataset))

    validation_size = len(dataset) - train_size

    train_subset, validation_subset = random_split(
        dataset,
        [train_size, validation_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    print("\nTraining samples:", len(train_subset))
    print("Validation samples:", len(validation_subset))

    # --------------------------------------------------------
    # Standardize features using training data only
    # --------------------------------------------------------

    train_indices = train_subset.indices
    validation_indices = validation_subset.indices

    train_features = dataset.features[train_indices]
    train_labels = dataset.labels[train_indices]

    validation_features = dataset.features[validation_indices]
    validation_labels = dataset.labels[validation_indices]

    feature_mean = train_features.mean(dim=0)

    feature_std = train_features.std(dim=0, unbiased=False)

    # Prevent division by zero
    feature_std = torch.where(
        feature_std == 0,
        torch.ones_like(feature_std),
        feature_std
    )

    train_features = (train_features - feature_mean) / feature_std

    validation_features = (
        validation_features - feature_mean
    ) / feature_std

    # --------------------------------------------------------
    # Create DataLoaders
    # --------------------------------------------------------

    train_dataset = TensorDataset(train_features, train_labels)

    validation_dataset = TensorDataset(
        validation_features,
        validation_labels
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nTraining batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    # --------------------------------------------------------
    # Create model, loss function and optimizer
    # --------------------------------------------------------

    model = MLP(input_size=30, num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # Train for 30 epochs
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MODEL TRAINING")
    print("=" * 65)

    for epoch in range(EPOCHS):

        training_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        validation_accuracy = evaluate_model(
            model,
            validation_loader
        )

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Loss: {training_loss:.4f} "
            f"Validation Accuracy: {validation_accuracy:.2f}%"
        )

    # --------------------------------------------------------
    # Evaluate trained model before saving
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("VALIDATION BEFORE SAVING")
    print("=" * 65)

    accuracy_before_saving = evaluate_model(
        model,
        validation_loader
    )

    print(
        f"Validation Accuracy Before Saving: "
        f"{accuracy_before_saving:.2f}%"
    )

    # --------------------------------------------------------
    # Save model state_dict
    # --------------------------------------------------------

    torch.save(model.state_dict(), MODEL_PATH)

    print("\nModel saved successfully:", MODEL_PATH)

    # --------------------------------------------------------
    # Create a NEW model and load saved weights
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("LOADING SAVED MODEL")
    print("=" * 65)

    loaded_model = MLP(input_size=30, num_classes=2).to(device)

    loaded_state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    loaded_model.load_state_dict(loaded_state)

    loaded_model.eval()

    print("New model created successfully.")
    print("Saved weights loaded successfully.")
    print("Model evaluation mode:", not loaded_model.training)

    # --------------------------------------------------------
    # Evaluate loaded model
    # --------------------------------------------------------

    accuracy_after_loading = evaluate_model(
        loaded_model,
        validation_loader
    )

    print(
        f"Validation Accuracy After Loading: "
        f"{accuracy_after_loading:.2f}%"
    )

    # --------------------------------------------------------
    # Confirm identical accuracy
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MODEL ACCURACY COMPARISON")
    print("=" * 65)

    print(f"Before saving : {accuracy_before_saving:.2f}%")
    print(f"After loading : {accuracy_after_loading:.2f}%")

    if abs(accuracy_before_saving - accuracy_after_loading) < 1e-9:
        print("\nSUCCESS: Both accuracies are IDENTICAL!")
    else:
        print("\nWARNING: Accuracy values do not match.")

    # --------------------------------------------------------
    # Make loaded model available for predict()
    # --------------------------------------------------------

    inference_model = loaded_model

    # --------------------------------------------------------
    # Test prediction with one validation row
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("SINGLE ROW PREDICTION")
    print("=" * 65)

    sample_features = dataset.features[validation_indices[0]]

    predicted_label, probability = predict(sample_features)

    class_names = {
        0: "Malignant",
        1: "Benign"
    }

    print("Predicted label:", predicted_label)
    print("Predicted class:", class_names[predicted_label])
    print(f"Prediction probability: {probability * 100:.2f}%")

    # --------------------------------------------------------
    # BONUS: SAVE FULL TRAINING CHECKPOINT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BONUS: SAVE FULL TRAINING CHECKPOINT")
    print("=" * 65)

    checkpoint = {
        "epoch": EPOCHS,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_loss": training_loss,
        "validation_accuracy": accuracy_before_saving
    }

    torch.save(checkpoint, CHECKPOINT_PATH)

    print("Full checkpoint saved:", CHECKPOINT_PATH)

    # --------------------------------------------------------
    # BONUS: LOAD CHECKPOINT AND RESUME TRAINING
    # --------------------------------------------------------

    resume_model = MLP(input_size=30, num_classes=2).to(device)

    resume_optimizer = torch.optim.Adam(
        resume_model.parameters(),
        lr=LEARNING_RATE
    )

    saved_checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    resume_model.load_state_dict(
        saved_checkpoint["model_state_dict"]
    )

    resume_optimizer.load_state_dict(
        saved_checkpoint["optimizer_state_dict"]
    )

    start_epoch = saved_checkpoint["epoch"]

    print("\nCheckpoint loaded successfully.")
    print("Resuming from epoch:", start_epoch)

    # Demonstrate continuing for 5 additional epochs
    additional_epochs = 5

    print("\nRESUMED TRAINING")

    for epoch in range(start_epoch, start_epoch + additional_epochs):

        resumed_loss = train_one_epoch(
            resume_model,
            train_loader,
            criterion,
            resume_optimizer
        )

        resumed_accuracy = evaluate_model(
            resume_model,
            validation_loader
        )

        print(
            f"Epoch [{epoch + 1}] "
            f"Loss: {resumed_loss:.4f} "
            f"Validation Accuracy: {resumed_accuracy:.2f}%"
        )

    print("\nTraining resumed successfully!")

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 65)

    print("Model file:", MODEL_PATH)
    print("Checkpoint file:", CHECKPOINT_PATH)

    print(
        f"Identical accuracy: "
        f"{accuracy_before_saving:.2f}% == "
        f"{accuracy_after_loading:.2f}%"
    )


# ============================================================
# WINDOWS MAIN GUARD
# ============================================================

if __name__ == "__main__":
    main()

