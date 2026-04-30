#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt
from pdb import set_trace

np.random.seed(100)

text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
N_type = len(text_labels)

def load_MNIST_data():
    import torchvision
    from torchvision import transforms
    mnist_train = torchvision.datasets.FashionMNIST(
        root="./data", train=True, transform=transforms.ToTensor(), download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="./data", train=False, transform=transforms.ToTensor(), download=True)
    def to_numpy(input_data):
        output_data = []
        output_label = []
        for data, label in input_data:
            output_data.append(data)
            output_label.append(label)
        output_data = np.array(output_data)
        output_label = np.array(output_label)
        return output_data, output_label
    train_data, train_label = to_numpy(mnist_train)
    test_data, test_label = to_numpy(mnist_test)
    return train_data, train_label, test_data, test_label


def DataLoader(data, label, batch_size = 64):
    N_data = data.shape[0]
    index_random = np.arange(N_data)
    np.random.shuffle(index_random)
    for i in range(0, N_data, batch_size):
        selected_index = index_random[i: min(N_data, i + batch_size)]
        yield data[selected_index], label[selected_index]

def convert_to_onehot(label):
    assert len(label.shape) == 1
    N_data = len(label)
    label_onehot = np.full( (N_data, N_type), 0)
    label_onehot[np.arange(N_data), label] = 1
    return label_onehot

def relu(X):
	#return np.where(X >= 1, X, 0)
	return np.maximum(X, 0.0)

def softmax(X):
    X_ = X - np.max(X, axis = 1)[:, np.newaxis]
    exp_X_ = np.exp(X_)
    return exp_X_ / exp_X_.sum(axis = 1)[:, np.newaxis]

def CrossEntropyLoss(X, y_true):
    X_ = X - np.max(X, axis = 1)[:, np.newaxis]
    exp_X_ = np.exp(X_)
    log_y_hat = X_ - np.log(exp_X_.sum(axis = 1)[:, np.newaxis])
    loss =  -(y_true * log_y_hat).sum(axis = 1)
    return loss.mean()


class NeuralNetwork(object):
    def __init__(self, N_feature, N_type, N_hidden):
        self.N_feature = N_feature
        self.N_type = N_type
        self.N_hidden = N_hidden
        self.W1 = np.random.normal(0.0, 0.01, size = (N_feature, N_hidden))
        self.b1 = np.zeros( (N_hidden) )
        self.W2 = np.random.normal(0.0, 0.01, size = (N_hidden, N_type))
        self.b2 = np.zeros( (N_type) )

    

    def forward(self, X):
        self.N_batch = X.shape[0]
        X = X.reshape(-1, self.N_feature) # (N_batch, N_feature)
        self.X = X
        self.O1 = np.matmul(X, self.W1) + self.b1
        self.H = relu(self.O1) # (N_batch, N_hidden)
        self.O2 = np.matmul(self.H, self.W2) + self.b2 # (N_batch, N_type)
        self.y_hat = softmax(self.O2)

    def predict(self, X):
        X = X.reshape(-1, self.N_feature)
        O1 = np.matmul(X, self.W1) + self.b1
        H = relu(O1)
        O2 = np.matmul(H, self.W2) + self.b2
        y_hat = softmax(O2)
        return y_hat

    
    
    def compute_loss(self, y_true):
        
        self.y_true = y_true
        self.loss = CrossEntropyLoss(self.O2, y_true)

    def backward(self):
        self.dL_dO2 = 1 / self.N_batch * (self.y_hat - self.y_true) # (n_batch, n_type)
        self.dL_dW2 = np.matmul(self.H.T, self.dL_dO2) # (N_hidden, N_type)
        self.dL_db2 = self.dL_dO2.sum(axis = 0) # (N_type)
        self.dL_dH = np.matmul(self.dL_dO2, self.W2.T) # (N_batch, N_hidden)
        self.dL_dO1 = np.where(self.O1 >= 0, self.dL_dH, 0.0) # (N_batch, N_hidden)
        self.dL_dW1 = np.matmul(self.X.T, self.dL_dO1) # (N_feature, N_hidden)
        self.dL_db1 = self.dL_dO1.sum(axis = 0) # (N_hidden)

    def optimize_SGD(self, lr):
        self.W1 -= lr * self.dL_dW1
        self.b1 -= lr * self.dL_db1
        self.W2 -= lr * self.dL_dW2
        self.b2 -= lr * self.dL_db2

    def test(self, X, y_true):
        N_data = X.shape[0]
        y_hat = self.predict(X)
        loss = - (y_true * np.log(y_hat)).sum(axis = 1)
        acc = np.sum(np.argmax(y_hat, axis = 1) == np.argmax(y_true, axis = 1)) / N_data
        return loss.mean(), acc
    
    def train(self, train_data, train_label, N_epoch, lr, batch_size, test_data = None, test_label = None):
        train_label = convert_to_onehot(train_label)
        if test_label is not None:
            test_label = convert_to_onehot(test_label)
        for i_epoch in range(N_epoch):
            train_loader = DataLoader(train_data, train_label, batch_size = batch_size)
            for train_data_batch, train_label_batch in train_loader:
                self.forward(train_data_batch)
                self.compute_loss(train_label_batch)
                self.backward()
#print("before:", self.W2)
#set_trace()
                self.optimize_SGD(lr = lr)
#print("after:", self.W2)
#print("Train loss = ", self.loss)
            if test_data is not None:
                loss_test, acc_test = self.test(test_data, test_label)
                print("Epoch %d: loss = %.6f, acc = %.2f %%" % (i_epoch + 1, loss_test, acc_test * 100))

    
if __name__ == "__main__":

    train_data, train_label, test_data, test_label = load_MNIST_data()

    N_feature = train_data.shape[1] * train_data.shape[2] * train_data.shape[3]

    objNN = NeuralNetwork(N_feature = N_feature, N_type = N_type, N_hidden = 256)
    objNN.train(
        train_data = train_data,
        train_label = train_label,
        N_epoch = 10,
        lr = 0.1,
        batch_size = 256,
        test_data = test_data,
        test_label = test_label,
    )






