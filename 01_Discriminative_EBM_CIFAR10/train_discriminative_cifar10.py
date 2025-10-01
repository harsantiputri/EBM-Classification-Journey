import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os # For checking if model file exists

# 1. Set device: This correctly selects GPU if available, otherwise CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Enhanced Model Architecture
class EBVisionModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.energy_head = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.energy_head(self.backbone(x))

# Enhanced Data Loading with Augmentation
def load_cifar10(batch_size=64):
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

    # 2. OPTIMIZATION: Use num_workers and pin_memory for faster data loading to GPU
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader

# Training Loop with Early Stopping
def train_ebm(model, train_loader, test_loader, optimizer, num_epochs=50):
    # 3. Move model to the selected device
    model.to(device)
    
    # Loss with label smoothing to prevent overconfidence
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)
    # Scheduler to adjust learning rate based on validation loss
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    # Early stopping setup
    best_acc = 0.0
    patience = 7 # Increased patience slightly
    epochs_no_improve = 0
    best_model_path = 'best_model.pth'
    
    history = {'train_loss': [], 'test_loss': [], 'test_acc': []}

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss = 0.0

        for images, labels in train_loader:
            # 4. Move data batch to the selected device
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            energies = model(images)
            loss = loss_function(-energies, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # Gradient clipping
            optimizer.step()
            
            epoch_train_loss += loss.item()

        # Validation
        model.eval()
        epoch_test_loss, correct = 0.0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                # 4. Move data batch to the selected device
                images, labels = images.to(device), labels.to(device)
                energies = model(images)
                loss = loss_function(-energies, labels)
                epoch_test_loss += loss.item()
                correct += (torch.argmax(-energies, dim=1) == labels).sum().item()

        # Calculate metrics
        epoch_train_loss /= len(train_loader)
        epoch_test_loss /= len(test_loader)
        test_acc = 100 * correct / len(test_loader.dataset)
        
        scheduler.step(epoch_test_loss)
        
        # Store metrics
        history['train_loss'].append(epoch_train_loss)
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | "
              f"Train Loss: {epoch_train_loss:.4f} | "
              f"Test Loss: {epoch_test_loss:.4f} | "
              f"Test Acc: {test_acc:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.1e}")

        # Early stopping logic
        if test_acc > best_acc:
            best_acc = test_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'\nEarly stopping at epoch {epoch+1}. Best accuracy: {best_acc:.2f}%')
                break

    # Load the best performing model
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
    
    # Plot results
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label="Train Loss")
    plt.plot(history['test_loss'], label="Test Loss")
    plt.title("Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['test_acc'], label="Test Accuracy", color="green")
    plt.title("Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return best_acc

# Main execution block
if __name__ == "__main__":
    # Hyperparameters
    learning_rate = 1e-3
    num_epochs = 50
    batch_size = 128

    # Initialize
    model = EBVisionModel(num_classes=10)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    # Load data
    train_loader, test_loader = load_cifar10(batch_size=batch_size)

    # Train
    final_best_accuracy = train_ebm(
        model, train_loader, test_loader, optimizer, num_epochs
    )
    
    # The training function already finds and reports the best accuracy
    print(f"\nTraining complete. Final best model test accuracy: {final_best_accuracy:.2f}%")