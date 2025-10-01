import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Define working directory and paths ---
WORKING_DIR = "EBM_CIFAR100"
DATA_DIR = os.path.join(WORKING_DIR, "data")
MODEL_PATH = os.path.join(WORKING_DIR, "cifar100_adapted_resnet_best_model.pth")

os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# --- ADAPTED ResNet ARCHITECTURE ---
def get_cifar_adapted_resnet(num_classes=100):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    print("Loaded pre-trained ResNet-18 and adapted it for CIFAR-100.")
    return model


# Data loading
def load_cifar100(batch_size=128, data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    train_dataset = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, test_loader


# --- TRAINING LOOP ---
def train_ebm(model, train_loader, test_loader, optimizer, scheduler, num_epochs, best_model_path):
    model.to(device)
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    best_acc = 0.0
    patience = 30
    epochs_no_improve = 0
    history = {'train_loss': [], 'test_loss': [], 'test_acc': []}

    print("\n--- Starting Training with Adapted ResNet ---")
    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        
        scheduler.step()
        
        model.eval()
        epoch_test_loss, correct = 0.0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = loss_function(logits, labels)
                epoch_test_loss += loss.item()
                correct += (torch.argmax(logits, dim=1) == labels).sum().item()

        epoch_train_loss /= len(train_loader)
        epoch_test_loss /= len(test_loader)
        test_acc = 100 * correct / len(test_loader.dataset)
        
        history['train_loss'].append(epoch_train_loss)
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | "
              f"Train Loss: {epoch_train_loss:.4f} | "
              f"Test Loss: {epoch_test_loss:.4f} | "
              f"Test Acc: {test_acc:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.1e}")

        if test_acc > best_acc:
            print(f"Accuracy improved: {best_acc:.2f}% -> {test_acc:.2f}%. Saving model to {best_model_path}")
            best_acc = test_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'\nEarly stopping at epoch {epoch+1}. Best accuracy: {best_acc:.2f}%')
                break
    
    # The best model is already saved to disk.
    return best_acc


# Main execution block
if __name__ == "__main__":
    NUM_CLASSES = 100
    NUM_EPOCHS = 200
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 5e-4

    # --- Ensure a clean slate for the experiment ---
    if os.path.exists(MODEL_PATH):
        print(f"WARNING: Found existing model at '{MODEL_PATH}'. Deleting for a clean run.")
        os.remove(MODEL_PATH)

    model = get_cifar_adapted_resnet(num_classes=NUM_CLASSES)
    
    print(f"Loading CIFAR-100 dataset into '{DATA_DIR}'...")
    train_loader, test_loader = load_cifar100(batch_size=BATCH_SIZE, data_dir=DATA_DIR)
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)

    final_best_accuracy = train_ebm(
        model, train_loader, test_loader, optimizer, scheduler, NUM_EPOCHS, best_model_path=MODEL_PATH
    )
    
    print(f"\nTraining complete. Final best model test accuracy on CIFAR-100: {final_best_accuracy:.2f}%")