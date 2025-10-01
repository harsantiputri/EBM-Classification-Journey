### Model 001c-CELEBA-GPU
* Task definition
> * Repurpose model 001c to work with CelebA dataset.
> * CelebA dataset has 40 binary attributes for each image, not some 100 mutually exclusive classes = multi-label problem


* Changelog:
> * Working directory
> * Dataset CelebA, dataset and transforms --> dataset is by default rectangular we rezise to square shape (64x64)
> * Loss function switch from CrossEntropyLoss to Binary Cross-Entropy with Logits (BCEWtithLogitsLoss)
> * Accuracy metric --> switch from torch.argmax to the sigmoid of the logits and then compare against all 40 true labels
> * final layer will output num_attributes (40) values instead of num_classes
---
### Takeaway
* High performance achieved -- demonstrate that the model architecture, loss function, and training setup fits!
* Early stopping -- feature instead of problem. Peak performance at epoch 12, and failed to improve eversince. Script stopped the process in order to prevent overfitting and wasting time (and money!!)
* Model learned quickly --> learning rate (2e-4) and optimizer (Adam) were effective
---
### Per-attribute Accuracy
* Higher than 92% Accuracy
> Attributes: Bald, Eyeglasses, Wearing_Hat, Male, Goatee, No_Beard, Gray_Hair
> Our model is highly reliable for identifying prominent accessories and demographic features.
* 80% - 92% Accuracy
> Our model has learned to recognize more complex and nuanced attributes but is sometimes limited by the inherent ambiguity in the labels themselves.
* Lower than 80% Accuracy
> * Fine-Grained Geometry (Oval_Face, Pointy_Nose) is the most important technical insight.
> * These attributes depend on precise geometric ratios and contours of the face.
> * Our model is processing 64x64 images. At this low resolution, the subtle curvature of a jawline or the exact angle of a nose tip is blurred and loses critical information.
> * The low resolution is the primary bottleneck for these features.
> * Our model's performance is limited by the inherent subjectivity of some labels and, more importantly, by the low image resolution which prevents it from analyzing fine geometric details.
* Our model's performance perfectly aligns with what we'd expect from a good computer vision model trained from scratch. It has learned to be an expert at identifying prominent, unambiguous, and often imbalanced features, while it struggles with attributes that are either subjective or require fine-grained geometric understanding.