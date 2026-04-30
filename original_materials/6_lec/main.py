#!/usr/bin/env python

import numpy as np
from pdb import set_trace

from mini_torch import Tensor
from mini_torch.nn import Module
from mini_torch.nn import Linear, ReLU
from mini_torch.functional import softmax, CrossEntropyLoss
from mini_torch.optim import SGD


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


class NeuralNetwork(Module):
    def __init__(self, N_feature, N_class, N_hidden):
        super().__init__()
        self.N_feature = N_feature
        self.N_class = N_class
        self.N_hidden = N_hidden
        self.Linear1 = Linear(N_feature, N_hidden)
        self.ReLU = ReLU()
        self.Linear2 = Linear(N_hidden, N_class)
        self.loss = CrossEntropyLoss()


    def forward(self, X):
        X = X.reshape(-1, self.N_feature)
        return self.Linear2(self.ReLU(self.Linear1(X)))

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
        return self.loss(logits, target)

    def optimal_SGD_step(self, lr):
        for p in self.parameters():
            p.data -= lr * p.grad

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

def test(objNN, test_data, test_label):
    N_data = test_data.shape[0]
    logits = objNN.forward(test_data)
    prob = softmax(logits)
    loss = objNN.compute_loss(logits, test_label)
    res = prob.data.argmax(axis = 1)
    acc = np.sum(res == test_label.data) / N_data
    return loss.data, acc

def train(objNN, train_data, train_label, N_epoch, lr, batch_size, test_data = None, test_label = None):

    objOptim = SGD(objNN.parameters(), lr = lr)

    if test_data is not None:
        test_data = Tensor(test_data)
        test_label = Tensor(test_label)
    for i_epoch in range(N_epoch):
        objNN.parameters_autograd_on()
        data_loader = DataLoader(train_data, train_label, batch_size = batch_size)

        for train_X_batch, train_y_batch in data_loader:
            #objNN.zero_grad()
            objOptim.zero_grad()
            logits = objNN.forward(train_X_batch)
            loss = objNN.compute_loss(logits, train_y_batch)
            loss.backward()
            objNN.optimal_SGD_step(lr = lr)
            #objOptim.step()

        if test_data is not None:
            objNN.parameters_autograd_off()
            loss, acc = test(objNN, test_data, test_label)
            print("Epoch #%d - loss = %.6f, acc = %.2f %%" % (i_epoch + 1, loss, acc * 100))  

if __name__ == "__main__":
    train_data, train_label, test_data, test_label = load_MNIST_data()
    N_data = train_data.shape[0]
    N_feature = train_data.shape[1] * train_data.shape[2] * train_data.shape[3]
    N_hidden = 256
    objNN = NeuralNetwork(N_feature = N_feature, N_class = N_class, N_hidden = N_hidden) 
    train(objNN,
        train_data = train_data,
        train_label = train_label,
        N_epoch = 100,
        lr = 0.1,
        batch_size = 256,
        test_data = test_data,
        test_label = test_label,
    )





                
                
        




