Machine Learning Basics — Regression, Classification, Neural Nets

This project contains implementations of fundamental machine learning algorithms from scratch in Python, along with experiments on synthetic and real datasets. The code is organized into three tasks:

**1. Linear Regression & Gradient Descent**

**Objectives**

- Understand cost function, gradients, feature scaling.
- Compare gradient descent vs normal equations.
- Experiment with polynomial features and bias/variance.

**Exercises**

- Implemented univariate and multivariate linear regression with gradient descent.
- Plotted cost vs iterations with different learning rates.
- Added polynomial features (degree 2–6) and feature scaling.
- Implemented closed-form solution via normal equation.
- Evaluated models using MSE and RMSE.

**Datasets**

Synthetic noisy polynomial dataset (generated).

**Evaluation**

- Train/validation/test split.
- Learning curves for bias/variance detection.
- RMSE comparison across polynomial degrees.

**Outputs**

- Plots saved in /img/
- Metrics saved in /data/

**2. Logistic Regression & Classification Basics**

**Objectives**

- Implement binary logistic regression with gradient descent and L-BFGS optimization.
- Add L2 regularization and visualize its effect on decision boundaries.
- Compute classification metrics (confusion matrix, precision, recall, F1, ROC/AUC).

**Exercises**

- Logistic regression cost and gradient implemented from scratch.
- Regularization added and tested.
- Confusion matrix, ROC curve, and AUC implemented.

**Datasets**

Pima Indians Diabetes dataset (UCI).
Synthetic linearly separable and non-separable data for visualization.

**Evaluation**

- Stratified train/validation/test splits.
- AUC and F1 used for model comparison.
- Threshold tuning and class weighting supported.

**Outputs**

- Plots saved in /img/
- Metrics saved in /data/

**3. Neural Networks (Shallow, 1 Hidden Layer)**

**Objectives**

- Build a feedforward neural network with one hidden layer.
- Implement backpropagation and verify gradients numerically.
- Experiment with activation functions (sigmoid, ReLU) and weight initialization (Xavier, He).
- Visualize decision boundaries.

**Exercises**

- Forward pass and backprop implemented manually.
- Gradient checking added for verification.
- Trained with SGD/mini-batch gradient descent.
- Training/validation accuracy and loss curves plotted.

**Datasets**

- Digits dataset (scikit-learn, subset of MNIST).

**Evaluation**

- Training history tracked and saved.
- Test accuracy reported for each dataset.

**Outputs**

- Loss and accuracy curves saved in /img/nn/.
- Decision boundary plots saved in /img/nn/.
- Training metrics saved in /data/nn/.

Each script runs independently:

python LinearRegression.py
python LogisticRegression.py
python NeuralNetwork.py


Results will be saved in /img/ and /data/.
