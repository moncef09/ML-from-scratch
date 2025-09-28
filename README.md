# Machine Learning from Scratch

This repository contains a collection of machine‑learning algorithms implemented **from scratch** using only the core Python scientific stack.  Each notebook demonstrates how a particular algorithm works by building it up with NumPy and other basic tools, without relying on high‑level libraries such as `scikit‑learn` or `tensorflow` for the model implementation.  The goal is to demystify how these models operate under the hood and provide educational examples for students and practitioners.

## Contents

| Notebook | Description | Key concepts |
|---|---|---|
| **`SVM_from_scratch.ipynb`** | Implements a Support Vector Machine (SVM) classifier using mini‑batch stochastic gradient descent.  It demonstrates how to formulate the hinge loss, compute gradients manually and iteratively update the weight vector and bias.  A synthetic 3‑D dataset is generated to visualize the separating hyperplane and the evolution of the loss. | Hinge loss, gradient computation, mini‑batch updates |
| **`logistic_regression_from_scratch.ipynb`** | Builds a binary logistic regression classifier from first principles.  The notebook computes the sigmoid activation, gradient of the cross‑entropy loss and uses batch gradient descent to learn parameters.  The Breast Cancer dataset from `sklearn` is used to evaluate accuracy, precision, recall and F1 score, and to explore how the learning rate, number of iterations and decision threshold affect performance. | Sigmoid function, cross‑entropy loss, performance metrics |
| **`linear_regression_from_scratch.ipynb`** | Explores several variants of linear regression on the Boston housing dataset.  It shows the closed‑form solution for ordinary least squares and ridge regression, evaluates mean squared error with K‑fold cross‑validation, and implements gradient descent versions of standard, LASSO and elastic‑net regressors.  Polynomial feature expansion is also demonstrated. | Ordinary least squares, regularization (ridge, LASSO, elastic‑net), polynomial features, gradient descent |
| **`neural_network_digits_from_scratch.ipynb`** | Implements a two‑layer feed‑forward neural network to classify digits from the `sklearn` digits dataset.  Three activation functions (sigmoid, tanh and ReLU) are explored by passing them as parameters.  The network is trained with back‑propagation and evaluated on a test set to report accuracy. | Feed‑forward neural networks, back‑propagation, activation functions |
| **`kmeans_clustering_from_scratch.ipynb`** | Provides a manual implementation of the K‑Means clustering algorithm along with a K‑Means++ initialization routine.  It clusters synthetic 2‑D data and demonstrates how to apply the algorithm to a flattened image to perform colour quantisation. | K‑Means clustering, K‑Means++ initialization, image segmentation |
| **`convolutional_neural_network_from_scratch.ipynb`** | Builds a simple convolutional neural network (CNN) for MNIST digit classification using hand‑written layers.  It defines convolution, average pooling, a 1×1 convolution layer and a softmax output layer.  The network is trained with cross‑entropy loss to demonstrate end‑to‑end learning. | Convolution layers, pooling, softmax, cross‑entropy loss |

## Running the examples

These notebooks rely on common Python packages such as NumPy and matplotlib.  Some use `scikit‑learn` to load datasets and evaluate metrics, and the CNN example uses the Keras MNIST loader for convenience.  To run a particular example, install the dependencies and open the notebook in Jupyter:

```bash
pip install numpy matplotlib scikit‑learn pandas pillow

# optional: for the CNN example
pip install keras

jupyter notebook SVM_from_scratch.ipynb
jupyter notebook logistic_regression_from_scratch.ipynb
jupyter notebook linear_regression_from_scratch.ipynb
jupyter notebook neural_network_digits_from_scratch.ipynb
jupyter notebook kmeans_clustering_from_scratch.ipynb
jupyter notebook convolutional_neural_network_from_scratch.ipynb
```

Each notebook contains a demonstration showing how to load data, train the model and evaluate its performance.  Feel free to modify the hyperparameters to see how they influence learning.

## About

The implementations in this repository are designed for educational purposes.  They prioritise clarity over efficiency and do not include all optimisations used in production libraries.  Nevertheless, building models from scratch is a valuable exercise for understanding the mathematics and computational steps behind modern machine‑learning algorithms.