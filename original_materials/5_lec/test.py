#!/usr/bin/env python

import numpy as np
from pdb import set_trace

#from mini_torch import *
import torch
from torch import tensor as Tensor
from torch import relu
from torch.nn import Module, Linear
from torch.nn import CrossEntropyLoss
from torch.nn.functional import softmax
cross_entropy = CrossEntropyLoss(reduction = "mean")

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
        #yield Tensor(data[selected_index]), Tensor(label[selected_index])
        yield Tensor(data[selected_index]), Tensor(label[selected_index], dtype=torch.long)


class NeuralNetwork(Module):
    def __init__(self, N_feature, N_class, N_hidden):
        super().__init__()
        self.N_feature = N_feature
        self.N_class = N_class
        self.N_hidden = N_hidden
        self.Linear1 = Linear(N_feature, N_hidden)
        self.Linear2 = Linear(N_hidden, N_class)


    def forward(self, X):
        X = X.reshape(-1, self.N_feature)
        return self.Linear2(relu(self.Linear1(X)))

    def parameters_autograd_on(self):
        for p in self.parameters():
            p.requires_grad = True

    def parameters_autograd_off(self):
        for p in self.parameters():
            p.requires_grad = False
    def predict(self, X):
        X = X.reshape(-1, self.N_feature)
        logits = self.forward(X)
        return softmax(logits)

    def compute_loss(self, logits, target):
        return cross_entropy(logits, target)

    def optimal_SGD_step(self, lr):
        for p in self.parameters():
#p.data = p.data - lr * p.grad
            p.data -= lr * p.grad

    def zero_grad(self):
        for p in self.parameters():
            #p.zero_grad()
            if p.grad is not None:
                p.grad.zero_()

    def test(self, test_data, test_label):
        N_data = test_data.shape[0]
        logits = self.forward(test_data)
        prob = softmax(logits)
        loss = self.compute_loss(logits, test_label)
        res = prob.data.argmax(axis = 1)
        acc = (res == test_label.data).sum() / N_data
        return loss.data, acc

    def train(self, train_data, train_label, N_epoch, lr, batch_size, test_data = None, test_label = None):

        if test_data is not None:
            test_data = Tensor(test_data)
            test_label = Tensor(test_label, dtype = torch.long)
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
    N_hidden = 256
    objNN = NeuralNetwork(N_feature = N_feature, N_class = N_class, N_hidden = N_hidden) 
    objNN.train(
        train_data = train_data,
        train_label = train_label,
        N_epoch = 100,
        lr = 0.1,
        batch_size = 256,
        test_data = test_data,
        test_label = test_label,
    )





                
                
        




