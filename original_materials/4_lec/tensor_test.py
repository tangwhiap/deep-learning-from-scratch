#!/usr/bin/env python

from torch import *

x = Tensor([1,2,3,4,5])
x.requires_grad_(True)

print(x.grad)
S = x.sum()
print(S)

S.backward()
print(x.grad)

x.grad.zero_()

print(x.grad)

y = Tensor([2,4,6,8,10])
y.requires_grad_(True)

z = x + y

z.sum().backward()
print(x.grad)
print(y.grad)

A = x * y
A.sum().backward()
print(x.grad)
print(y.grad)

x.grad.zero_()
y.grad.zero_()

A = x * y
A.sum().backward()
print(x.grad)
print(y.grad)


