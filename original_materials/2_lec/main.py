#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt
from pdb import set_trace

text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
N_type = len(text_labels)

np.random.seed(333)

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

def show_image2(ax, img, label_onehot = None, label2_onehot = None):
    ax.imshow(img)
    if label_onehot is not None:
        ax.set_title(text_labels[np.argmax(label_onehot)] + "; " + text_labels[np.argmax(label2_onehot)])
    return ax

def show_image3(ax, img, label = None):
    ax.imshow(img)
    if label is not None:
        ax.set_title(label)
    return ax

train_data, train_label, test_data, test_label = load_MNIST_data()

def convert_to_one_hot(label):
    N_data = len(label)
    label_onehot = np.zeros( (N_data, N_type) )
    label_onehot[ np.arange(N_data), label ] = 1
    return label_onehot

train_label_onehot = convert_to_one_hot(train_label)
test_label_onehot = convert_to_one_hot(test_label)


"""
for i in range(10):
    N_data = train_data.shape[0]
    ind = int(np.random.rand() * N_data)
    show_image(train_data, ind, label = train_label)

for i in range(10):
    N_data = test_data.shape[0]
    ind = int(np.random.rand() * N_data)
    show_image(test_data, ind, label = test_label)
"""

def DataLoader(data, label, batch_size = 64):
    N_data = data.shape[0]
    random_index = np.arange(N_data)
    np.random.shuffle(random_index)
    for i in range(0, N_data, batch_size):
        index_selected = random_index[i: min(i + batch_size, N_data)]
        yield data[index_selected], label[index_selected]

data_loader = DataLoader(train_data, train_label_onehot)

#for i_train, i_label in data_loader:
#    print(i_train.shape, i_label.shape)

def softmax(X):
    exp_X = np.exp(X)
    return exp_X / np.sum(exp_X, axis = 1)[:, np.newaxis]

def softmax2(X):
    X_ = X - X.max(axis = 1)[:, np.newaxis]
    exp_X = np.exp(X_)
    return exp_X / np.sum(exp_X, axis = 1)[:, np.newaxis]

def cross_entropy(y_hat, y_label_onehot):
    # y_hat (n_data, N_type), y_label_onehot (n_data, N_type)
    loss = - (y_label_onehot * np.log(y_hat)).sum(axis = 1)
    return loss.mean()

def CrossEntropyLoss(X, y_label_onehot):
    X_ = X - X.max(axis = 1)[:, np.newaxis]
    exp_X = np.exp(X_)
    log_y_hat = X_ - np.log(np.sum(exp_X, axis = 1)[:, np.newaxis])
    loss = - (y_label_onehot * log_y_hat).sum(axis = 1)
    return loss.mean()


def train(train_data, train_label_onehot, n_epoch = 10, batch_size = 64, lr = 0.01, test_data = None, test_label_onehot = None):
    N_feature = train_data.shape[1] * train_data.shape[2] * train_data.shape[3]
    W = np.random.normal(0.0, 0.01, size = (N_feature, N_type))
    b = np.zeros( (N_type) )

    for i_epoch in range(n_epoch):
        data_loader = DataLoader(train_data, train_label_onehot)
        for i_train_batch, i_label_onehot_batch in data_loader:
            X = i_train_batch.reshape(-1, N_feature)
            N_batch = X.shape[0]
            y_true = i_label_onehot_batch
            O = np.matmul(X, W) + b
            y_hat = softmax2(O)
            #loss = cross_entropy(y_hat, y_true)
            loss = CrossEntropyLoss(O, y_true)
            #print( np.abs(loss - loss2).max() )

            dL_dO = 1 / N_batch * (y_hat - y_true) # (n_data, n_type)
            dL_dW = np.matmul(X.T, dL_dO) # (n_feature, n_type)
            dL_db = np.sum(dL_dO * 1, axis = 0) # (n_type)

            W -= lr * dL_dW
            b -= lr * dL_db
            #print(b)
            #print(loss)

        #print("train loss = ", loss)
        
        if test_data is not None:
            X = test_data.reshape(-1, N_feature)
            N_test_data = X.shape[0]
            y_true = test_label_onehot
            y_hat = softmax(np.matmul(X, W) + b)
            loss = cross_entropy(y_hat, y_true)
            N_correct = np.sum(np.argmax(y_hat, axis = 1) == np.argmax(y_true, axis = 1))
            acc = N_correct / N_test_data
            print("Epoch = ", i_epoch + 1, "test loss = ", loss, "; test acc = ", acc * 100, "%")


    return W, b    

def test(W, b, test_data, test_label_onehot, show_num = 10):
    N_feature = test_data.shape[1] * test_data.shape[2] * test_data.shape[3]
    X = test_data.reshape(-1, N_feature)
    N_test_data = X.shape[0]
    y_true = test_label_onehot
    y_hat = softmax(np.matmul(X, W) + b)
    loss = cross_entropy(y_hat, y_true)
    N_correct = np.sum(np.argmax(y_hat, axis = 1) == np.argmax(y_true, axis = 1))
    acc = N_correct / N_test_data
    print("test loss = ", loss, "; test acc = ", acc * 100, "%")
    ind_random = np.arange(N_test_data)
    np.random.shuffle(ind_random)
    fig, axes = plt.subplots(2, 5, figsize = (12, 5))
    axes = axes.ravel()
    for ind, i in enumerate(ind_random[:show_num]):
        img = test_data[i][0]
        label = y_hat[i, :]
        show_image2(axes[ind], img, label_onehot = label, label2_onehot = y_true[i, :])
    plt.show()

def plot_parameters(W, b):
    N_feature, N_type = W.shape
    L_img = int(np.sqrt(N_feature))
    assert len(b) == N_type
    fig, axes = plt.subplots(2, 5, figsize = (12, 5))
    axes = axes.ravel()
    for ind in range(N_type):
        img = W[:, ind].reshape( (L_img, L_img) )
        label = text_labels[ind] + ("; b=%.2f" % (b[ind]))
        show_image3(axes[ind], img, label = label)
    plt.show()


if __name__ == "__main__":
    W, b = train(train_data, train_label_onehot,
            n_epoch = 100, 
            batch_size = 64,
            lr = 0.001,
            test_data = test_data,
            test_label_onehot = test_label_onehot,
         )
    test(W, b, test_data, test_label_onehot)
    plot_parameters(W, b)


