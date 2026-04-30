#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from pdb import set_trace
np.random.seed(333)

def generate_data(w, b, n_data, sigma = 1):
    if len(w.shape) == 1:
        w = w.reshape(len(w), 1)
    X = np.random.normal(0, 1, (n_data, len(w)))
    y = np.matmul(X, w) + b + np.random.normal(0, sigma, (n_data, 1))
    return X, y

w_true = np.array([5.0, 2.0, 0.0])
b_true = 1314
n_data = 1000
X, y_true = generate_data(w_true, b_true, n_data)
X_vali, y_vali = generate_data(w_true, b_true, 100)

def plot_data(X, y, w = None, b = None):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = y[:, 0]

    sc = ax.scatter(x1, x2, x3, c=y[:, 0], cmap='viridis', s = 1)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_zlabel("y")

    if w is not None:
        xlim1, xlim2 = ax.get_xlim()
        ylim1, ylim2 = ax.get_ylim()
        X_plot = np.linspace(xlim1, xlim2, 100)
        Y_plot = np.linspace(ylim1, ylim2, 100)
        X_plot, Y_plot = np.meshgrid(X_plot, Y_plot)
        Z_plot = X_plot * w[0] + Y_plot * w[1] + b
        ax.plot_surface(X_plot, Y_plot, Z_plot, color='red', alpha=0.3)
    #plt.colorbar(sc, label="y value")

    plt.show()


def train_one_by_one(X, y_true, X_vali = None, y_vali = None):
    w = np.array([0.0, 0.0, 0.0]).reshape(3, 1)
    b = 0.0
    alpha = 0.01

    for i_epoch in range(5000):
        for i in range(X.shape[0]):

            xi = X[i, :]
            n_feature = len(xi)

            yi_true = y_true[i]

            yi_hat = np.matmul(xi, w) + b

            L = 0.5 * (yi_hat - yi_true) ** 2

            #set_trace()
            dL_dw = ((yi_hat - yi_true) * xi).reshape(n_feature, 1)
            dL_db = (yi_hat - yi_true)[0]

            w -= alpha * dL_dw
            b -= alpha * dL_db
            #print("L=", L,"w=", w.flatten(), "b=", b)
        if X_vali is not None:
            y_hat_vali = np.matmul(X_vali, w) + b
            L = (0.5 * (y_hat_vali - y_vali) ** 2).mean()
            print("Epoch = ", i_epoch + 1, "L = ", L)
    return w, b


def sampler1(n):
    return int(np.random.rand() * n) + 1

def sampler2(n):
    index = np.arange(n) + 1
    np.random.shuffle(index)
    for i in index:
        yield i

def DataLoader(X, y_true, batch_size):
    n_data, n_feature = X.shape
    assert y_true.shape[0] == n_data
    seq_index = np.arange(n_data)
    np.random.shuffle(seq_index)
    for i in range(0, n_data, batch_size):
        index_selected = seq_index[i: min(i + batch_size, n_data)]
        yield X[index_selected, :], y_true[index_selected]

def train_minibatch(X, y_true, alpha = 0.1, batch_size = 64, X_vali = None, y_vali = None):

    w = np.array([0.0, 0.0, 0.0]).reshape(3, 1)
    b = 0.0


    for i_epoch in range(1000):

        data_loader = DataLoader(X, y_true, batch_size)
        for X_batch, y_batch in data_loader:

            n_batch, n_feature = X_batch.shape


            y_batch_hat = np.matmul(X_batch, w) + b

            L = (0.5 * (y_batch_hat - y_batch) ** 2).mean(axis = 0)

            dL_dw = 1 / n_batch * np.matmul(X_batch.T, y_batch_hat - y_batch)
            dL_db = (y_batch_hat - y_batch).mean(axis = 0)[0]


            w -= alpha * dL_dw
            b -= alpha * dL_db
            #print("*L=", L,"w=", w.flatten(), "b=", b)

        if X_vali is not None:
            y_hat_vali = np.matmul(X_vali, w) + b
            L = (0.5 * (y_hat_vali - y_vali) ** 2).mean()
            print("Epoch = ", i_epoch + 1, "L = ", L)
    return w, b




if __name__ == "__main__":
    #w, b = train_one_by_one(X, y_true, X_vali = X_vali, y_vali = y_vali)
    #print(w, b)
    #sampler = sampler2(10)
    #for num in sampler:
        #print(num)
    #data_loader = DataLoader(X, y_true, 64)
    #for X_batch, y_batch in data_loader:
        #print(X_batch.shape, y_batch.shape)
        #print(X_batch, y_batch)

    w, b = train_minibatch(X, y_true, X_vali = X_vali, y_vali = y_vali)
    print(w, b)
#plot_data(X, y_true, w = w, b = b)   
