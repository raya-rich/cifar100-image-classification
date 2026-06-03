# CIFAR-100 Image Classification with CNN

A deep learning project implementing and experimenting with Convolutional Neural Networks (CNN) for image classification using the CIFAR-100 dataset. The project systematically explores how different hyperparameter choices affect model accuracy.

## Table of Contents
- Overview
- Dataset
- Model Architecture
- Experiments
- Results
- Key Findings
- Project Structure
- Built With
- Course

## Overview

This project trains a CNN from scratch on two subsets of the CIFAR-100 dataset.
The goal is to explore how various hyperparameter changes, including network depth, activation functions, optimizers, batch sizes, and learning rates affect classification accuracy.

Starting from a baseline CNN with 65% accuracy, systematic experiments improved the model to **71.2% accuracy** on Subset 1.

## Dataset

CIFAR-100 contains 60,000 colour images (32×32 pixels) across 100 fine-grained classes, with 500 training and 100 test images per class.

Two subsets of 10 classes each were extracted to keep training time manageable on CPU

### Subset 1 - Fruits/Vegetables + Vehicles
| Class | Type |
|---|---|
| Apple | Fruit |
| Mushroom | Vegetable |
| Orange | Fruit |
| Pear | Fruit |
| Sweet Pepper | Vegetable |
| Bicycle | Vehicle |
| Bus | Vehicle |
| Motorcycle | Vehicle |
| Pickup Truck | Vehicle |
| Train | Vehicle |

### Subset 2 - Animals
| Class | Class |
|---|---|
| Beaver | Lion |
| Fox | Hamster |
| Otter | Worm |
| Wolf | Bear |
| Leopard | Tiger |

**Sample sizes:**
- 250 training images per class (2,500 total)
- 50 test images per class (500 total)
- Pixel values normalised to [0.0, 1.0]
- Labels one-hot encoded

## Model Architecture

### Baseline CNN

Input (32×32×3)
↓
Conv2D(32) → Conv2D(32) → MaxPooling → Dropout(0.25)
↓
Conv2D(64) → Conv2D(64) → MaxPooling → Dropout(0.25)
↓
Conv2D(128) → MaxPooling → Dropout(0.25)
↓
Flatten → Dense(256) → Dropout(0.5) → Softmax(10)

### Best Configuration
Input (32×32×3)
↓
Conv2D(32) → Conv2D(32) → MaxPooling → Dropout(0.25)   [ELU]
↓
Conv2D(64) → Conv2D(64) → MaxPooling → Dropout(0.25)   [ELU]
↓
Conv2D(128) → MaxPooling → Dropout(0.25)               [ELU]
↓
Conv2D(256) → Dropout(0.25)                            [ELU]
↓
Flatten → Dense(256) → Dropout(0.5) → Softmax(10)      [ReLU]
---

## Experiments

### Experiment 1 - Batch Size
| Batch Size | Test Accuracy |
|---|---|
| 16 | **69.4%** |
| 32 (baseline) | 65.0% |
| 64 | 65.0% |
| 128 | 64.2% |

### Experiment 2 - Optimizer & Learning Rate
| Optimizer | Learning Rate | Test Accuracy |
|---|---|---|
| Adam | 0.001 (baseline) | **65.0%** |
| Adam | 0.0001 | 62.0% |
| Adam | 0.01 | 10.0% |
| SGD | 0.001 | 54.6% |
| RMSprop | 0.001 | 64.0% |

### Experiment 3 - Activation Functions
| Conv Activation | Dense Activation | Test Accuracy |
|---|---|---|
| ELU | ReLU | **69.8%** |
| ReLU (baseline) | ReLU | 65.0% |
| ReLU | Sigmoid | 64.4% |
| Tanh | ReLU | 63.2% |
| ELU | ELU | 61.8% |

### Experiment 4 - Conv/Pool Layer Depth
| Configuration | Test Accuracy |
|---|---|
| 4 blocks (32→64→128→256) | **71.2%** |
| 3 blocks baseline | 65.0% |
| 2 blocks | 61.0% |
| Wider filters | 67.0% |
| Large 5×5 kernels | 63.2% |

### Experiment 5 - Dense Layer Size & Depth
| Dense Units | Test Accuracy |
|---|---|
| 256 (baseline) | **65.0%** |
| 128 | 63.0% |
| 512 | 63.8% |
| 1024 | 62.0% |
| 256 + 128 (two layers) | 63.4% |

## Results

| Model | Subset 1 (fruits/vehicles) | Subset 2 (animals) |
|---|---|---|
| Baseline CNN | 65.0% | 50.0% |
| Best Config | **71.2%** | 47.8% |
| Random Chance | 10.0% | 10.0% |

**Best configuration:**
- 4 convolutional blocks (32 → 64 → 128 → 256 filters)
- ELU activation in conv layers, ReLU in dense layers
- Adam optimizer, learning rate = 0.001
- Batch size = 16
- Dense(256) head

## Key Findings

- **Depth matters most** - adding a 4th conv block gave the biggest single improvement (+6.2%)
- **ELU > ReLU** in conv layers - allows small negative values, richer feature learning
- **Smaller batches help** - batch=16 updates weights more frequently on a small dataset
- **Adam lr=0.001 is hard to beat** - lr=0.01 completely failed (10% accuracy)
- **Combining good settings doesn't always help** - hyperparameter interactions are non-linear
- **Dataset difficulty matters** - animal classes dropped baseline from 65% to 50% due to visual similarity at 32×32
- **Best settings don't always transfer** - optimal config for Subset 1 performed slightly worse on Subset 2
