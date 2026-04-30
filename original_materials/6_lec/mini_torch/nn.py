#!/usr/bin/env python

from .functional import ReLU as func_ReLU
from .functional import CrossEntropyLoss as func_CrossEntropyLoss
from .core import Tensor, Parameter

import numpy as np

class Module:
    def __init__(self):
        pass

    def parameters(self):
        params = []
        for item in self.__dict__.values():
            if isinstance(item, Parameter):
                params.append(item)
            if isinstance(item, Module):
                params = params + item.parameters()
        return params

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
            

class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        W_init = np.random.normal(0, 0.01, size = (in_features, out_features))
        b_init = np.zeros( (out_features) )
        self.W = Parameter(W_init)
        self.b = Parameter(b_init)

    def forward(self, X):
        return X @ self.W + self.b

#def relu(*args):
#    objReLU = ReLU()
#    return objReLU.apply(*args)

#def cross_entropy(*args):
#    objCEL = CrossEntropyLoss()
#    return objCEL.apply(*args)


class ReLU(Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        objReLU = func_ReLU()
        return objReLU.apply(X)

#class CrossEntropyLoss(Module):
#    def __init__(self):
#        super().__init__()
#
#    def forward(self, *args, **kwargs):
#        objCEL = func_CrossEntropyLoss()
#        return objCEL.apply(*args, **kwargs)

