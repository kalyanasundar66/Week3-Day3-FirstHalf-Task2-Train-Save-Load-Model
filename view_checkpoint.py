
import torch

CHECKPOINT_PATH = "training_checkpoint.pt"

# Load checkpoint safely onto CPU
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("=" * 60)
print("TRAINING CHECKPOINT DETAILS")
print("=" * 60)

print("\n1. CHECKPOINT KEYS")
print(checkpoint.keys())

print("\n2. MODEL INFORMATION")
model_state = checkpoint["model_state_dict"]

print("Number of model parameters:",
      len(model_state))

for name, value in model_state.items():
    print(f"{name}: {value.shape}")

print("\n3. OPTIMIZER INFORMATION")
optimizer_state = checkpoint["optimizer_state_dict"]

print("Optimizer state keys:",
      optimizer_state.keys())

print("Number of optimizer states:",
      len(optimizer_state["state"]))

print("\n4. TRAINING INFORMATION")

for key in checkpoint:
    if key not in ["model_state_dict", "optimizer_state_dict"]:
        print(f"{key}: {checkpoint[key]}")

print("\n" + "=" * 60)
print("CHECKPOINT INSPECTION COMPLETED")
print("=" * 60)
