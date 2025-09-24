#!/usr/bin/env python3
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss

def one_hot(y, k):
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1
    return Y

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / np.sum(expz, axis=1, keepdims=True)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_grad(a):
    return a * (1.0 - a)

def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def init_params(n_input, n_hidden, n_output, hidden_activation='relu', init_method='he'):
    if hidden_activation == 'relu':
        if init_method == 'he':
            W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2.0 / n_input)
        else:
            W1 = np.random.randn(n_input, n_hidden) * 0.01
    else:
        W1 = np.random.randn(n_input, n_hidden) * np.sqrt(1.0 / n_input)
    b1 = np.zeros((1, n_hidden))
    W2 = np.random.randn(n_hidden, n_output) * np.sqrt(1.0 / n_hidden)
    b2 = np.zeros((1, n_output))
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}

def forward_pass(X, params, hidden_activation='relu'):
    W1, b1, W2, b2 = params['W1'], params['b1'], params['W2'], params['b2']
    Z1 = X.dot(W1) + b1
    if hidden_activation == 'relu':
        A1 = relu(Z1)
    else:
        A1 = sigmoid(Z1)
    Z2 = A1.dot(W2) + b2
    A2 = softmax(Z2)
    cache = {'X': X, 'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
    return A2, cache

def compute_loss(A2, Y_onehot):
    eps = 1e-12
    return -np.mean(np.sum(Y_onehot * np.log(A2 + eps), axis=1))

def backward_pass(params, cache, Y_onehot, hidden_activation='relu', reg_lambda=0.0):
    m = cache['X'].shape[0]
    W2 = params['W2']
    A1, A2 = cache['A1'], cache['A2']
    X = cache['X']
    dZ2 = (A2 - Y_onehot) / m
    dW2 = A1.T.dot(dZ2) + (reg_lambda / m) * W2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2.dot(W2.T)
    if hidden_activation == 'relu':
        dZ1 = dA1 * relu_grad(cache['Z1'])
    else:
        dZ1 = dA1 * sigmoid_grad(A1)
    dW1 = X.T.dot(dZ1) + (reg_lambda / m) * params['W1']
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    grads = {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}
    return grads

def pack_params(params):
    return np.concatenate([params['W1'].ravel(), params['b1'].ravel(), params['W2'].ravel(), params['b2'].ravel()])

def unpack_params(theta_vec, shapes):
    idx = 0
    W1_size = shapes['W1']
    b1_size = shapes['b1']
    W2_size = shapes['W2']
    b2_size = shapes['b2']
    W1 = theta_vec[idx:idx+W1_size].reshape(shapes['W1_shape'])
    idx += W1_size
    b1 = theta_vec[idx:idx+b1_size].reshape(shapes['b1_shape'])
    idx += b1_size
    W2 = theta_vec[idx:idx+W2_size].reshape(shapes['W2_shape'])
    idx += W2_size
    b2 = theta_vec[idx:idx+b2_size].reshape(shapes['b2_shape'])
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}

def pack_grads(grads):
    return np.concatenate([grads['dW1'].ravel(), grads['db1'].ravel(), grads['dW2'].ravel(), grads['db2'].ravel()])

def numerical_gradient_check(X, Y_onehot, params, hidden_activation='relu', reg_lambda=0.0, epsilon=1e-5, tol=1e-6):
    shapes = {
        'W1': params['W1'].size,
        'b1': params['b1'].size,
        'W2': params['W2'].size,
        'b2': params['b2'].size,
        'W1_shape': params['W1'].shape,
        'b1_shape': params['b1'].shape,
        'W2_shape': params['W2'].shape,
        'b2_shape': params['b2'].shape
    }
    theta = pack_params(params)
    num_grad = np.zeros_like(theta)
    for i in range(len(theta)):
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[i] += epsilon
        theta_minus[i] -= epsilon
        p_plus = unpack_params(theta_plus, shapes)
        p_minus = unpack_params(theta_minus, shapes)
        A2_plus, _ = forward_pass(X, p_plus, hidden_activation=hidden_activation)
        loss_plus = compute_loss(A2_plus, Y_onehot) + (reg_lambda / (2 * X.shape[0])) * (np.sum(p_plus['W1']**2) + np.sum(p_plus['W2']**2))
        A2_minus, _ = forward_pass(X, p_minus, hidden_activation=hidden_activation)
        loss_minus = compute_loss(A2_minus, Y_onehot) + (reg_lambda / (2 * X.shape[0])) * (np.sum(p_minus['W1']**2) + np.sum(p_minus['W2']**2))
        num_grad[i] = (loss_plus - loss_minus) / (2 * epsilon)
    A2, cache = forward_pass(X, params, hidden_activation=hidden_activation)
    grads = backward_pass(params, cache, Y_onehot, hidden_activation=hidden_activation, reg_lambda=reg_lambda)
    anal_grad = pack_grads(grads)
    diff = np.linalg.norm(num_grad - anal_grad) / (np.linalg.norm(num_grad) + np.linalg.norm(anal_grad) + 1e-12)
    return diff, num_grad, anal_grad

def update_params_sgd(params, grads, lr):
    params['W1'] -= lr * grads['dW1']
    params['b1'] -= lr * grads['db1']
    params['W2'] -= lr * grads['dW2']
    params['b2'] -= lr * grads['db2']

def train_nn(X_train, y_train, X_val, y_val, n_hidden=64, hidden_activation='relu', init_method='he', reg_lambda=0.0, lr=0.1, epochs=100, batch_size=32, do_grad_check=False, img_dir='img', data_dir='data'):
    n_input = X_train.shape[1]
    classes = np.unique(y_train)
    n_output = len(classes)
    params = init_params(n_input, n_hidden, n_output, hidden_activation=hidden_activation, init_method=init_method)
    shapes = {'W1_shape': params['W1'].shape, 'b1_shape': params['b1'].shape, 'W2_shape': params['W2'].shape, 'b2_shape': params['b2'].shape}
    if do_grad_check:
        idx = np.random.choice(X_train.shape[0], min(5, X_train.shape[0]), replace=False)
        X_small = X_train[idx]
        y_small = y_train[idx]
        Y_small_onehot = one_hot(y_small, n_output)
        diff, num_grad, anal_grad = numerical_gradient_check(X_small, Y_small_onehot, params, hidden_activation=hidden_activation, reg_lambda=reg_lambda)
        print("Gradient check difference:", diff)
        if diff > 1e-6:
            print("Warning: gradient check difference is large. Aborting training.")
            return None
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    n_samples = X_train.shape[0]
    for epoch in range(1, epochs+1):
        perm = np.random.permutation(n_samples)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]
        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            Y_batch_onehot = one_hot(y_batch, n_output)
            A2, cache = forward_pass(X_batch, params, hidden_activation=hidden_activation)
            grads = backward_pass(params, cache, Y_batch_onehot, hidden_activation=hidden_activation, reg_lambda=reg_lambda)
            update_params_sgd(params, grads, lr)
        A2_train, _ = forward_pass(X_train, params, hidden_activation=hidden_activation)
        train_loss = compute_loss(A2_train, one_hot(y_train, n_output)) + (reg_lambda / (2 * X_train.shape[0])) * (np.sum(params['W1']**2) + np.sum(params['W2']**2))
        train_pred = np.argmax(A2_train, axis=1)
        train_acc = accuracy_score(y_train, train_pred)
        A2_val, _ = forward_pass(X_val, params, hidden_activation=hidden_activation)
        val_loss = compute_loss(A2_val, one_hot(y_val, n_output)) + (reg_lambda / (2 * X_val.shape[0])) * (np.sum(params['W1']**2) + np.sum(params['W2']**2))
        val_pred = np.argmax(A2_val, axis=1)
        val_acc = accuracy_score(y_val, val_pred)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        if epoch % max(1, epochs//10) == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")
    os.makedirs(img_dir, exist_ok=True)
    plt.figure()
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend()
    plt.title('Loss curves')
    plt.savefig(os.path.join(img_dir, 'nn_loss_curve.png'), bbox_inches='tight', dpi=150)
    plt.close()
    plt.figure()
    plt.plot(history['train_acc'], label='train_acc')
    plt.plot(history['val_acc'], label='val_acc')
    plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.legend()
    plt.title('Accuracy curves')
    plt.savefig(os.path.join(img_dir, 'nn_acc_curve.png'), bbox_inches='tight', dpi=150)
    plt.close()
    os.makedirs(data_dir, exist_ok=True)
    df_hist = pd.DataFrame(history)
    df_hist.to_csv(os.path.join(data_dir, 'nn_training_history.csv'), index=False)
    return params, history

def run_digits_experiment(img_dir='img', data_dir='data'):
    digits = load_digits()
    X = digits.data
    y = digits.target
    X = X / 16.0
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    params, history = train_nn(X_train_s, y_train, X_val_s, y_val, n_hidden=64, hidden_activation='relu', init_method='he', reg_lambda=0.01, lr=0.1, epochs=80, batch_size=64, do_grad_check=True, img_dir=img_dir, data_dir=data_dir)
    if params is None:
        print("Training aborted due to gradient check failure.")
        return
    A2_test, _ = forward_pass(X_test_s, params, hidden_activation='relu')
    test_pred = np.argmax(A2_test, axis=1)
    test_acc = accuracy_score(y_test, test_pred)
    df_test = pd.DataFrame([{'dataset': 'digits', 'test_accuracy': test_acc}])
    df_test.to_csv(os.path.join(data_dir, 'nn_test_metrics_digits.csv'), index=False)
    print("Digits test accuracy:", test_acc)

def run_moons_experiment(img_dir='img', data_dir='data'):
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=42)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    params, history = train_nn(X_train_s, y_train, X_val_s, y_val, n_hidden=32, hidden_activation='relu', init_method='he', reg_lambda=0.01, lr=0.1, epochs=80, batch_size=32, do_grad_check=True, img_dir=img_dir, data_dir=data_dir)
    if params is None:
        print("Training aborted due to gradient check failure.")
        return
    A2_test, _ = forward_pass(X_test_s, params, hidden_activation='relu')
    test_pred = np.argmax(A2_test, axis=1)
    test_acc = accuracy_score(y_test, test_pred)
    os.makedirs(img_dir, exist_ok=True)
    x_min, x_max = X_test_s[:,0].min()-1, X_test_s[:,0].max()+1
    y_min, y_max = X_test_s[:,1].min()-1, X_test_s[:,1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = forward_pass(grid, params, hidden_activation='relu')[0]
    Z = np.argmax(probs, axis=1).reshape(xx.shape)
    plt.figure(figsize=(8,6))
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.Paired)
    plt.scatter(X_test_s[:,0], X_test_s[:,1], c=y_test, edgecolor='k', cmap=plt.cm.Paired)
    plt.title('Decision boundary (moons) - NN')
    plt.savefig(os.path.join(img_dir, 'nn_db_moons.png'), bbox_inches='tight', dpi=150)
    plt.close()
    df_test = pd.DataFrame([{'dataset': 'moons', 'test_accuracy': test_acc}])
    df_test.to_csv(os.path.join(data_dir, 'nn_test_metrics_moons.csv'), index=False)
    print("Moons test accuracy:", test_acc)

def main():
    img_dir = os.path.join(os.getcwd(), 'img')
    data_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    run_digits_experiment(img_dir=img_dir, data_dir=data_dir)
    run_moons_experiment(img_dir=img_dir, data_dir=data_dir)

if __name__ == "__main__":
    main()
