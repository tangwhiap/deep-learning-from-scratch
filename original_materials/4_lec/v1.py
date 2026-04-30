#!/usr/bin/env python

import numpy as np
from pdb import set_trace

class Add():

    def __init__(self):
        self.elements = tuple()
        self.save_for_backward = {}

    def forward(self, left_element, right_element):
        out_data = left_element.data + right_element.data
        out_requires_grad = left_element.requires_grad or right_element.requires_grad
        out = Tensor(out_data, requires_grad = out_requires_grad)
        #out._prev = [left_element, right_element]
        self.elements = (left_element, right_element)
        self.save_for_backward = {
            "left_element_shape": left_element.shape,
            "right_element_shape": right_element.shape,
        }
        out.grad_fn = self
        return out

    def backward(self, grad_upstream):
        left_element_shape = self.save_for_backward["left_element_shape"]
        right_element_shape = self.save_for_backward["right_element_shape"]
        grad_left = np.ones( left_element_shape ) * grad_upstream
        grad_right = np.ones( right_element_shape ) * grad_upstream
        return grad_left, grad_right
        

class Sum():
    def __init__(self):
        self.elements = tuple()
        self.save_for_backward = {}

    def forward(self, element, axis = None):
        out_requires_grad = element.requires_grad
        out_data = element.data.sum(axis = axis)
        out = Tensor(out_data, requires_grad = out_requires_grad)
        #out._prev = [element]
        self.elements = (element,)
        self.save_for_backward = {
            "element_shape": element.shape,
        }
        out.grad_fn = self
        return out

    def backward(self, grad_upstream):
        return (np.ones(self.save_for_backward["element_shape"]) * grad_upstream, )

class MatMul():
    def __init__(self):
        self.elements = tuple()
        self.save_for_backward = {}

    def forward(self, left_element, right_element):
        out_data = np.matmul(left_element.data, right_element.data)
        out_requires_grad = left_element.requires_grad or right_element.requires_grad
        out = Tensor(out_data, requires_grad = out_requires_grad)
        self.elements = (left_element, right_element)
        self.save_for_backward = {
            "left_element_data": left_element.data,
            "right_element_data": right_element.data,
        }
        out.grad_fn = self
        return out

    def backward(self, grad_upstream):
        left_element_data = self.save_for_backward["left_element_data"]
        right_element_data = self.save_for_backward["right_element_data"]
        grad_left = np.matmul(grad_upstream, right_element_data.T)
        grad_right = np.matmul(left_element_data.T, grad_upstream)
        return grad_left, grad_right

        
class Tensor():

    def __init__(self, data, requires_grad = False):

        if not isinstance(data, np.ndarray):
            data = np.array(data)
        self.data = data
        self.requires_grad = requires_grad
        self.grad = None
        self.grad_fn = None
        #self._prev = []

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        string = "Tensor(" + str(self.data) + (", requires_grad = True" if self.requires_grad else "") + ")"
        return string

    def __add__(self, other):
        objAdd = Add()
        return objAdd.forward(self, other)

    def __matmul__(self, other):
        objMatMul = MatMul()
        return objMatMul.forward(self, other)

    def sum(self):
        objSum = Sum()
        return objSum.forward(self)

    def backward(self, grad_input):

        if not self.requires_grad:
            return
        self.grad = grad_input if self.grad is None else self.grad + grad_input
        if self.grad_fn is None:
            return

        grads_to_inputs = self.grad_fn.backward(grad_input)
        for parent, grad in zip(self.grad_fn.elements, grads_to_inputs):
            if parent.requires_grad:
                parent.backward(grad)

#test = "Add"
test = "MatMul"

if test == "Add":
    A = Tensor([1,2,3,4,5], requires_grad = True)
    B = Tensor([2,4,6,8,10], requires_grad = True)

    C = A + B
    S = C.sum()
    S.backward(np.ones(S.shape))
    print(S)
    print(A.grad)
    print(B.grad)

if test == "MatMul":
    A_data = np.random.rand(3,4)
    B_data = np.random.rand(4,5)
    A = Tensor(A_data, requires_grad = True)
    B = Tensor(B_data, requires_grad = True)
    C = A @ B
    S = C.sum()
    S.backward(np.ones(S.shape))
    print(A.grad, np.matmul(np.ones_like(C.data), B_data.T))
    print(B.grad, np.matmul(A_data.T, np.ones_like(C.data)))
    
  
