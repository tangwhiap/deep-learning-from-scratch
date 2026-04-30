# Re-export the most useful classes and functions from the package.
# This lets notebooks write `from mini_torch import Tensor, Linear, SGD`
# instead of importing from each internal file separately.
from .core import Parameter, Tensor
from .functional import CrossEntropyLoss, cross_entropy, relu, softmax
from .nn import Linear, Module, ReLU
from .optim import SGD

# __all__ is the public menu for `from mini_torch import *`.
# It also documents which names are intended for students to use directly.
__all__ = [
    "Tensor",
    "Parameter",
    "relu",
    "softmax",
    "cross_entropy",
    "CrossEntropyLoss",
    "Module",
    "Linear",
    "ReLU",
    "SGD",
]
