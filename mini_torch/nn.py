import numpy as np

from .core import Parameter
from .functional import relu


class Module:
    """A tiny version of torch.nn.Module."""

    def parameters(self):
        # Collect every trainable Parameter owned by this module.
        # This lets the training loop ask the whole model for parameters instead
        # of manually listing every layer's weight and bias.
        params = []
        for value in self.__dict__.values():
            # Direct parameter, such as self.weight or self.bias.
            if isinstance(value, Parameter):
                params.append(value)
            # Nested module, such as self.linear1 inside a larger model.
            elif isinstance(value, Module):
                params.extend(value.parameters())
            # Simple support for modules or parameters stored in lists/tuples.
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Parameter):
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def zero_grad(self):
        # Clear all gradients before the next backward pass. This mirrors the
        # PyTorch habit of calling optimizer.zero_grad() or model.zero_grad().
        for param in self.parameters():
            param.zero_grad()

    def __call__(self, *args, **kwargs):
        # Calling a Module like model(x) automatically runs forward(x).
        # This keeps model code short and familiar.
        return self.forward(*args, **kwargs)


class Linear(Module):
    def __init__(self, in_features, out_features):
        # weight maps input features to output features.
        # Shape: (in_features, out_features), so x @ weight works when
        # x has shape (batch_size, in_features).
        self.weight = Parameter(np.random.normal(0.0, 0.01, size=(in_features, out_features)))
        # bias adds one trainable offset for each output feature.
        # NumPy broadcasts this shape (out_features,) across the batch dimension.
        self.bias = Parameter(np.zeros(out_features))

    def forward(self, x):
        # Dense layer formula: output = x @ weight + bias.
        # If x is (batch_size, in_features), output is
        # (batch_size, out_features).
        return x @ self.weight + self.bias


class ReLU(Module):
    def forward(self, x):
        # ReLU has no trainable parameters, but wrapping it in a Module lets it
        # fit into the same model-building style as Linear layers.
        return relu(x)
