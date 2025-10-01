### Key Take aways
* The Core Strategy: Transfer Learning. Using a model pre-trained on ImageNet provided an immense head start that training from scratch couldn't match.
* The Critical Fix: Architectural Adaptation. Modifying the ResNet's first layer (conv1) and removing the initial maxpool was the essential step to make the pre-trained architecture compatible with the low-resolution CIFAR-100 images.
* A Robust Training Recipe:
> * Advanced Augmentation: AutoAugment created a more diverse and challenging training set, improving the model's generalization.
> * Sophisticated Optimizer & Scheduler: AdamW and CosineAnnealingLR managed the learning rate intelligently over the long training run, enabling both fast initial progress and precise final adjustments.
* Experimental Hygiene: Deleting the old model files ensured a clean, uncontaminated run where the results were trustworthy.

---
### Conclusion
* A custom model can be good (~77%), but has a ceiling.
* Naive transfer learning can be worse if the architecture is mismatched (~53-64%).
* Experimental contamination can give misleading results.
* By diagnosing each failure, we finally arrived at the correct, state-of-the-art strategy for this specific problem.