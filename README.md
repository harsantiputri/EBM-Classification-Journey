# The Energy-Based Model Classification Journey

This repository documents a research journey into the world of Energy-Based Models (EBMs) Classification, starting with simple discriminative classifiers, moving up to implementing ResNet-Style architecture. Each folder represents a distinct experiment, complete with its own code and analysis of the outcome.

The goal is to provide a clear, step-by-step narrative of the challenges and solutions encountered when working with EBMs.

## The Journey

This project is structured as a series of experiments:

*   **[Part 1: A Simple Discriminative EBM](./01_Discriminative_EBM_CIFAR10/)**
    *   **Goal:** Build a basic EBM for image classification on CIFAR-10.
    *   **Key Learning:** Demonstrates that the negative energies of a network can be treated as logits for `CrossEntropyLoss`, successfully avoiding the intractable partition function.

*   **[Part 2: Scaling Up to CIFAR-100](./02_Scaling_Up_CIFAR100/)**
    *   **Goal:** Adapt the model for the more challenging CIFAR-100 dataset, aiming for >80% accuracy.
    *   **Key Learning:** A simple CNN is insufficient. Success required implementing a ResNet-style architecture and leveraging transfer learning with careful architectural adaptation for small images.

*   **[Part 3: Adapting to Multi-Label Classification](./03_MultiLabel_EBM_CelebA/)**
    *   **Goal:** Modify the EBM for the multi-label CelebA attribute classification task.
    *   **Key Learning:** Demonstrates the flexibility of the EBM framework by switching the loss function to `BCEWithLogitsLoss` and adapting the evaluation metric.