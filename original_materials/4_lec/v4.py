#!/usr/bin/env python

import numpy as np
from pdb import set_trace

from mini_torch import *

text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
N_class = len(text_labels)
np.random.seed(100)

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
        yield Tensor(data[selected_index]), Tensor(label[selected_index])


class NeuralNetwork():
    def __init__(self, N_feature, N_class, N_hidden1, N_hidden2):
        self.N_feature = N_feature
        self.N_class = N_class
        self.N_hidden1 = N_hidden1
        self.N_hidden2 = N_hidden2
        self.W1 = Tensor(np.random.normal(0, 0.01, (self.N_feature, self.N_hidden1)))
        self.b1 = Tensor(np.zeros( (self.N_hidden1) ))
        self.W2 = Tensor(np.random.normal(0, 0.01, (self.N_hidden1, self.N_hidden2)))
        self.b2 = Tensor(np.zeros( (self.N_hidden2) ))
        self.W3 = Tensor(np.random.normal(0, 0.01, (self.N_hidden2, self.N_class)))
        self.b3 = Tensor(np.zeros( (self.N_class) ))

        self.parameters = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

#self.relu = relu
#self.cross_entropy = cross_entropy

    def parameters_autograd_on(self):
        for p in self.parameters:
            p.requires_grad = True

    def parameters_autograd_off(self):
        for p in self.parameters:
            p.requires_grad = False

    def forward(self, X):
        X = X.reshape(-1, self.N_feature)
        O1 = relu(X @ self.W1 + self.b1)
        O2 = relu(O1 @ self.W2 + self.b2)
        O3 = O2 @ self.W3 + self.b3
        return O3

    def predict(self, X):
        X = X.reshape(-1, self.N_feature)
        logits = self.forward(X)
        return softmax(logits)

    def compute_loss(self, logits, target):
        return cross_entropy(logits, target)

    def optimal_SGD_step(self, lr):
        for p in self.parameters:
#p.data = p.data - lr * p.grad
            p.data -= lr * p.grad

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()

    def test(self, test_data, test_label):
        N_data = test_data.shape[0]
        logits = self.forward(test_data)
        prob = softmax(logits)
        loss = self.compute_loss(logits, test_label)
        res = prob.data.argmax(axis = 1)
        acc = np.sum(res == test_label.data) / N_data
        return loss.data, acc

    def train(self, train_data, train_label, N_epoch, lr, batch_size, test_data = None, test_label = None):

        if test_data is not None:
            test_data = Tensor(test_data)
            test_label = Tensor(test_label)
        for i_epoch in range(N_epoch):
            self.parameters_autograd_on()
            data_loader = DataLoader(train_data, train_label, batch_size = batch_size)

            for train_X_batch, train_y_batch in data_loader:
                self.zero_grad()
                logits = self.forward(train_X_batch)
                loss = self.compute_loss(logits, train_y_batch)
                loss.backward()
                self.optimal_SGD_step(lr = lr)

            if test_data is not None:
                self.parameters_autograd_off()
                loss, acc = self.test(test_data, test_label)
                print("Epoch #%d - loss = %.6f, acc = %.2f %%" % (i_epoch + 1, loss, acc * 100))  

if __name__ == "__main__":
    train_data, train_label, test_data, test_label = load_MNIST_data()
    N_data = train_data.shape[0]
    N_feature = train_data.shape[1] * train_data.shape[2] * train_data.shape[3]
    N_hidden1 = 256
    N_hidden2 = 256
    objNN = NeuralNetwork(N_feature = N_feature, N_class = N_class, N_hidden1 = N_hidden1, N_hidden2 = N_hidden2) 
    objNN.train(
        train_data = train_data,
        train_label = train_label,
        N_epoch = 100,
        lr = 0.1,
        batch_size = 256,
        test_data = test_data,
        test_label = test_label,
    )





                
                
        




