# Build Your Own Brain - Linear Regression from Scratch

## Overview
This project implements a multiple linear regression
model from scratch using NumPy and Gradient Descent
on the California Housing dataset.

## Objectives
- Understand Linear Regression.
- Implement Gradient Descent from scratch.
- Investigate learning rates and feature scaling.
- Evaluate using MSE, MAE and R².
- Compare with scikit-learn.

## Technologies Used
- Python
- NumPy
- Matplotlib
- Scikit-learn
- Visual Studio Code

## Dataset
- California Housing Dataset
- Total samples: 20,640
- Input features: 8
- Training samples: 16,512
- Testing samples: 4,128

## Methodology
1. Load and explore the dataset.
2. Split training and testing data.
3. Standardize input features.
4. Initialize weights and bias.
5. Calculate predictions and loss.
6. Implement Gradient Descent.
7. Conduct learning rate experiments.
8. Investigate feature scaling.
9. Evaluate and compare models.

## Training Configuration
- Learning rate: 0.01
- Iterations: 1000
- Train-test split: 80:20
- Random state: 42

## Training Results

| Parameter | Value |
|---|---:|
| Initial MSE | 5.629742 |
| Final MSE | 0.524598 |
| Loss Reduction | 90.68% |

## Model Comparison

| Metric | Custom Model | Scikit-learn |
|---|---:|---:|
| MSE | 0.554580 | 0.555892 |
| MAE | 0.535207 | 0.533200 |
| R² | 0.576789 | 0.575788 |

## Visualizations

### Learning Curve
![Learning Curve](learning_curve.png)

### Learning Rate Comparison
![Learning Rate](learning_rate_comparison.png)

### Feature Scaling Comparison
![Feature Scaling](feature_scaling_comparison.png)

### Actual vs Predicted Values
![Predictions](actual_vs_predicted.png)

## Observations
- Gradient Descent successfully reduced training loss.
- Standardized features enabled stable convergence.
- Unscaled features caused divergence at a learning
  rate of 0.01.
- The custom model achieved performance comparable
  to scikit-learn.

## Conclusion
This project demonstrates the mathematical foundations
of Linear Regression, Gradient Descent, feature
standardization and model evaluation.

## Task
AI-ML-001 | Level 0
Task 6 - Build Your Own Brain