import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Define working directory and paths for CelebA ---
WORKING_DIR = "EBM_001C_CELEBA"
DATA_DIR = os.path.join(WORKING_DIR, "data")
MODEL_PATH = os.path.join(WORKING_DIR, "celeba_best_model.pth")

os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Model Architecture (Increased capacity for higher-res images) ---
class EBVisionModel(nn.Module):
    def __init__(self, num_attributes=40): # Changed from num_classes
        super().__init__()
        # A deeper backbone for 64x64 images
        self.backbone = nn.Sequential(
            # Input: (batch, 3, 64, 64)
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1), # -> (batch, 64, 32, 32)
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # -> (batch, 128, 16, 16)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), # -> (batch, 256, 8, 8)
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), # -> (batch, 512, 4, 4)
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(512, 1024, kernel_size=4, stride=1, padding=0), # -> (batch, 1024, 1, 1)
            nn.Flatten()
        )
        self.energy_head = nn.Linear(1024, num_attributes)

    def forward(self, x):
        return self.energy_head(self.backbone(x))

# --- Data Loading function for CelebA ---
def load_celeba(batch_size=128, data_dir='./data', image_size=64):
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # Use datasets.CelebA and specify the split
    train_dataset = datasets.CelebA(root=data_dir, split='train', download=True, transform=transform)
    valid_dataset = datasets.CelebA(root=data_dir, split='valid', download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, valid_loader

# --- Updated Training Loop for Multi-Label Classification ---
def train_ebm(model, train_loader, valid_loader, optimizer, num_epochs, best_model_path):
    model.to(device)
    # Use BCEWithLogitsLoss for multi-label tasks.
    loss_function = nn.BCEWithLogitsLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3, verbose=True)
    
    best_acc = 0.0
    patience = 7
    epochs_no_improve = 0
    history = {'train_loss': [], 'valid_loss': [], 'valid_acc': []}

    print("\n--- Starting Training on CelebA ---")
    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).float() # Labels must be float for BCE loss
            
            optimizer.zero_grad()
            energies = model(images)
            # For BCE, logits are -energies. Loss is calculated on each of the 40 attributes.
            loss = loss_function(-energies, labels)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()

        # Validation
        model.eval()
        epoch_valid_loss, total_correct, total_attributes = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device).float()
                
                energies = model(images)
                loss = loss_function(-energies, labels)
                epoch_valid_loss += loss.item()
                
                # --- Accuracy calculation for multi-label ---
                logits = -energies
                preds = (torch.sigmoid(logits) > 0.5).float() # Get binary predictions
                total_correct += (preds == labels).sum().item()
                total_attributes += labels.numel() # Total number of attributes (batch_size * 40)

        epoch_train_loss /= len(train_loader)
        epoch_valid_loss /= len(valid_loader)
        valid_acc = 100 * total_correct / total_attributes
        
        scheduler.step(epoch_valid_loss)
        
        history['train_loss'].append(epoch_train_loss)
        history['valid_loss'].append(epoch_valid_loss)
        history['valid_acc'].append(valid_acc)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | "
              f"Train Loss: {epoch_train_loss:.4f} | "
              f"Valid Loss: {epoch_valid_loss:.4f} | "
              f"Valid Acc: {valid_acc:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.1e}")

        if valid_acc > best_acc:
            print(f"Accuracy improved: {best_acc:.2f}% -> {valid_acc:.2f}%. Saving model to {best_model_path}")
            best_acc = valid_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'\nEarly stopping at epoch {epoch+1}. Best accuracy: {best_acc:.2f}%')
                break

    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
    
    # Plot
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label="Train Loss")
    plt.plot(history['valid_loss'], label="Validation Loss")
    plt.title("Loss over Epochs (CelebA)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['valid_acc'], label="Validation Accuracy", color="green")
    plt.title("Attribute Accuracy over Epochs (CelebA)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return best_acc

# Main execution block
if __name__ == "__main__":
    # --- Update Hyperparameters for CelebA ---
    NUM_ATTRIBUTES = 40
    learning_rate = 2e-4
    num_epochs = 20 # fewer epochs can still yield good results
    batch_size = 128

    # Initialize model with 40 output attributes
    model = EBVisionModel(num_attributes=NUM_ATTRIBUTES)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    # Load CelebA data
    print(f"Loading CelebA dataset into '{DATA_DIR}'...")
    train_loader, valid_loader = load_celeba(batch_size=batch_size, data_dir=DATA_DIR)

    # Train the model
    final_best_accuracy = train_ebm(
        model, train_loader, valid_loader, optimizer, num_epochs, best_model_path=MODEL_PATH
    )
    
    print(f"\nTraining complete. Final best model validation accuracy on CelebA: {final_best_accuracy:.2f}%")