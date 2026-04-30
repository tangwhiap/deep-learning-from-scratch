#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt
from pdb import set_trace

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
    #return mnist_train, mnist_test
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

def show_image(data, ind, label = None):
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(data[ind][0])
    if label is not None:
        ax.set_title(text_labels[label[ind]])
    plt.show()

train_data, train_label, test_data, test_label = load_MNIST_data()

