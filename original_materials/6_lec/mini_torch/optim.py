#!/usr/bin/env python

class SGD:
    def __init__(self, params, lr = 0.1):
        self.params = params
        self.lr = lr
    
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            p.data -= self.lr * p.grad 

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()
