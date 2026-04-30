#!/usr/bin/env python
#from typing import Any, TYPE_CHECKING

#if TYPE_CHECKING:
#    from .functional import Neg, Add, Sum, MatMul, HadamardProd

import numpy as np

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

    @property
    def size(self):
        return self.data.size

    def reshape(self, *args):
        return Tensor(self.data.reshape(*args), requires_grad = self.requires_grad)

    def zero_grad(self):
        if self.grad is not None:
            self.grad = self.grad * 0

    def __repr__(self):
        string = "Tensor(" + str(self.data) + (", requires_grad = True" if self.requires_grad else "") + ")"
        return string

    def __add__(self, other):
        from .functional import Add
        objAdd = Add()
        return objAdd.apply(self, other)

    def __neg__(self):
        from .functional import Neg
        objNeg = Neg()
        return objNeg.apply(self)

    def __sub__(self, other):
        return self.__add__(-other)

    def __mul__(self, other):
        from .functional import HadamardProd
        objMul = HadamardProd()
        return objMul.apply(self, other)

    def __matmul__(self, other):
        from .functional import MatMul
        objMatMul = MatMul()
        return objMatMul.apply(self, other)

    def sum(self):
        from .functional import Sum
        objSum = Sum()
        return objSum.apply(self)

    def backward(self, grad_input = None):

        if grad_input is None:
            assert len(self.shape) == 0
            grad_input = np.ones(self.shape)

        if not self.requires_grad:
            return

        assert grad_input.shape == self.shape
        self.grad = grad_input if self.grad is None else self.grad + grad_input
        if self.grad_fn is None:
            return

        grads_to_inputs = self.grad_fn.backward(grad_input)
        for parent, grad in zip(self.grad_fn.elements, grads_to_inputs):
            if parent.requires_grad:
                parent.backward(grad)


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad = True)
