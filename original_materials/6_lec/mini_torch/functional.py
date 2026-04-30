#!/usr/bin/env python

import numpy as np

from .core import Tensor, Parameter

class Function():
    def __init__(self):
        self.elements = tuple()
        self.save_for_backward = {}

    def apply(self, *args, **kwargs):
        out_requires_grad = False
        for element in args:
            out_requires_grad = out_requires_grad or element.requires_grad
        out_data = self.forward(*args, **kwargs)
        out = Tensor(out_data, requires_grad = out_requires_grad)
        out.grad_fn = self
        self.elements = args
        return out

    def __call__(self, *args, **kwargs):
        return self.apply(*args, **kwargs)

class ReLU(Function):

    def forward(self, element):
        mask = np.where(element.data >= 0, 1, 0)
        self.save_for_backward = {
            "mask": mask
        }
        return element.data * mask

    def backward(self, grad_upstream):
        mask = self.save_for_backward["mask"]
        return (grad_upstream * mask, )



class CrossEntropyLoss(Function):

    def forward(self, logits, target):
        N = logits.shape[0]
        logits_data = logits.data
        target_data = target.data
        max_logits = logits_data.max(axis = 1, keepdims = True)
        X = logits_data - max_logits
        exp_X = np.exp(X)
        sum_exp_X = exp_X.sum(axis = 1, keepdims = True)
        y_hat = exp_X / sum_exp_X
        log_y_hat = X - np.log(sum_exp_X)
        loss = -log_y_hat[np.arange(N), target_data]
        self.save_for_backward = {
            "N": N,
            "y_hat": y_hat,
            "target": target_data,
        }
        return loss.mean()

    def backward(self, grad_upstream):
        N = self.save_for_backward["N"]
        y_hat = self.save_for_backward["y_hat"]
        target = self.save_for_backward["target"]
        
        grad = y_hat.copy()
        grad[np.arange(N), target] -= 1.0
        grad = grad / N

        return grad * grad_upstream, None

#def cross_entropy(*args):
#    objCEL = CrossEntropyLoss()
#    return objCEL.apply(*args)



def softmax(logits):
    N = logits.shape[0]
    logits_data = logits.data
    max_logits = logits_data.max(axis = 1, keepdims = True)
    X = logits_data - max_logits
    exp_X = np.exp(X)
    sum_exp_X = exp_X.sum(axis = 1, keepdims = True)
    y_hat = exp_X / sum_exp_X
    return Tensor(y_hat, requires_grad = logits.requires_grad)

class Neg(Function):
    
    def forward(self, element):
        return -element.data

    def backward(self, grad_upstream):
        return (-grad_upstream, )

class Add(Function):

    def forward(self, left_element, right_element):
        out_data = left_element.data + right_element.data
        self.save_for_backward = {
            "left_element_shape": left_element.shape,
            "right_element_shape": right_element.shape,
        }
        return out_data

    def backward(self, grad_upstream):
        left_element_shape = self.save_for_backward["left_element_shape"]
        right_element_shape = self.save_for_backward["right_element_shape"]

        grad_left = self.sum_to_shape(grad_upstream, left_element_shape)
        grad_right = self.sum_to_shape(grad_upstream, right_element_shape)
        return grad_left, grad_right

    def sum_to_shape(self, grad_upstream, shape):
        if grad_upstream.shape == shape:
            return grad_upstream
        assert len(grad_upstream.shape) >= len(shape)
        shape_len_diff = len(grad_upstream.shape) - len(shape)
        target_shape = (1,) * shape_len_diff + shape
        grad_output = grad_upstream
        for i_axis, (grad_dim, target_dim) in enumerate(zip(grad_upstream.shape, target_shape)):
            if grad_dim != 1 and target_dim == 1:
                grad_output = grad_output.sum(axis = i_axis, keepdims = True)
            else:
                assert grad_dim == target_dim
        return grad_output.reshape(shape)

class Sum(Function):

    def forward(self, element, axis = None):
        out_data = element.data.sum(axis = axis)
        self.save_for_backward = {
            "element_shape": element.shape,
        }
        return out_data

    def backward(self, grad_upstream):
        return (np.ones(self.save_for_backward["element_shape"]) * grad_upstream, )

class MatMul(Function):


    def forward(self, left_element, right_element):
        out_data = np.matmul(left_element.data, right_element.data)
        self.save_for_backward = {
            "left_element_data": left_element.data,
            "right_element_data": right_element.data,
        }
        return out_data

    def backward(self, grad_upstream):
        left_element_data = self.save_for_backward["left_element_data"]
        right_element_data = self.save_for_backward["right_element_data"]
        grad_left = np.matmul(grad_upstream, right_element_data.T)
        grad_right = np.matmul(left_element_data.T, grad_upstream)
        return grad_left, grad_right

class HadamardProd(Function):

    def forward(self, left_element, right_element):
        out_data = left_element.data * right_element.data
        self.save_for_backward = {
            "left_element_data": left_element.data,
            "right_element_data": right_element.data,
        }
        return out_data

    def backward(self, grad_upstream):
        left_element_data = self.save_for_backward["left_element_data"]
        right_element_data = self.save_for_backward["right_element_data"]
        grad_left = grad_upstream * right_element_data
        grad_right = left_element_data * grad_upstream
        return grad_left, grad_right


