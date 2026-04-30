import numpy as np


def ensure_array(data):
    # Most of mini_torch is built on top of NumPy arrays.
    # If the input is already a NumPy array, keep it as-is so we do not
    # accidentally copy data or change its shape.
    if isinstance(data, np.ndarray):
        return data
    # If the user passes a Python list, scalar, or other array-like value,
    # convert it into a NumPy array so the rest of the code has one common
    # data format to work with.
    return np.array(data)


class Tensor:
    """A small NumPy-backed tensor with reverse-mode autodiff."""

    def __init__(self, data, requires_grad=False):
        # data is the actual numeric value carried by the Tensor.
        # Examples: a scalar loss, a vector of labels, or a matrix of features.
        self.data = ensure_array(data)
        # requires_grad tells the autograd system whether this Tensor should
        # receive gradients during backward(). Trainable parameters use True;
        # fixed data such as labels usually uses False.
        self.requires_grad = requires_grad
        # grad will hold d(final_output) / d(this_tensor). It starts as None
        # because no backward pass has happened yet.
        self.grad = None
        # grad_fn remembers the Function object that created this Tensor.
        # Leaf tensors, such as inputs or parameters created directly by the
        # user, have no creator, so their grad_fn stays None.
        self.grad_fn = None

    @property
    def shape(self):
        # Shape describes the layout of the data. For example:
        # (3,) is a vector with 3 values, and (64, 10) is a batch of 64 rows
        # with 10 values per row.
        return self.data.shape

    @property
    def size(self):
        # size is the total number of numbers stored in the tensor.
        # A tensor with shape (2, 3) has size 6.
        return self.data.size

    def __repr__(self):
        # __repr__ controls how a Tensor looks when printed in a notebook.
        # Showing requires_grad=True helps students see which values are tracked.
        suffix = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data}{suffix})"

    def zero_grad(self):
        # Gradients are accumulated by backward(), so training loops must clear
        # old gradients before computing a new batch's gradients.
        if self.grad is not None:
            # Keep the same shape as the old gradient, but reset every value to 0.
            self.grad = np.zeros_like(self.grad)

    def reshape(self, *shape):
        # Import inside the method to avoid circular imports:
        # core.py defines Tensor, while functional.py defines operations that
        # need Tensor. Delaying the import keeps both modules usable.
        from .functional import Reshape

        # Reshape is differentiable, so it is implemented as a Function.
        return Reshape().apply(self, shape)

    def sum(self, axis=None, keepdims=False):
        # Sum is also differentiable. It is commonly used to turn many values
        # into one scalar value, which is convenient before calling backward().
        from .functional import Sum

        return Sum().apply(self, axis=axis, keepdims=keepdims)

    def backward(self, grad_input=None):
        # backward() starts at this Tensor and recursively sends gradients back
        # through the computation graph that produced it.
        if grad_input is None:
            # If this Tensor is a scalar, the derivative of the Tensor with
            # respect to itself is 1. That is why scalar losses can call
            # backward() without passing an explicit gradient.
            if self.shape != ():
                raise ValueError("grad_input is required for non-scalar tensors")
            grad_input = np.ones_like(self.data)
        else:
            # If the caller supplies an initial gradient, normalize it to a
            # NumPy array so shape checks and math work consistently.
            grad_input = ensure_array(grad_input)

        # A gradient for a tensor must have the same shape as the tensor itself.
        # For example, a tensor of shape (3,) needs a gradient of shape (3,).
        if grad_input.shape != self.shape:
            raise ValueError(f"gradient shape {grad_input.shape} does not match tensor shape {self.shape}")

        # If this tensor was not marked for gradient tracking, there is nothing
        # to store and no reason to continue walking backward.
        if not self.requires_grad:
            return

        # Store the gradient. If this tensor receives gradient contributions
        # from more than one path in the graph, add them together.
        self.grad = grad_input if self.grad is None else self.grad + grad_input
        # If grad_fn is None, this tensor is a leaf. Leaves store gradients but
        # do not know how to pass gradients to earlier tensors.
        if self.grad_fn is None:
            return

        # Ask the operation that created this tensor how the upstream gradient
        # should be transformed for each parent input.
        grads_to_inputs = self.grad_fn.backward(grad_input)
        for parent, grad in zip(self.grad_fn.parents, grads_to_inputs):
            # Only continue into parents that require gradients. Some inputs,
            # such as labels in a loss function, are not differentiable.
            if parent.requires_grad and grad is not None:
                parent.backward(grad)

    def __add__(self, other):
        # Python calls __add__ for expressions like tensor + other.
        # as_tensor lets users add plain numbers or NumPy arrays to Tensors.
        from .functional import Add

        return Add().apply(self, as_tensor(other))

    def __radd__(self, other):
        # Python calls __radd__ for expressions like number + tensor.
        # Addition is symmetric, so we can reuse __add__.
        return self.__add__(other)

    def __neg__(self):
        # Python calls __neg__ for -tensor.
        from .functional import Neg

        return Neg().apply(self)

    def __sub__(self, other):
        # Subtraction is implemented as addition of the negative value:
        # a - b is the same as a + (-b).
        return self.__add__(-as_tensor(other))

    def __rsub__(self, other):
        # Python calls __rsub__ for expressions like number - tensor.
        # Convert the left value to a Tensor, then use the normal subtraction.
        return as_tensor(other).__sub__(self)

    def __mul__(self, other):
        # Python calls __mul__ for elementwise multiplication, tensor * other.
        from .functional import Mul

        return Mul().apply(self, as_tensor(other))

    def __rmul__(self, other):
        # Python calls __rmul__ for other * tensor.
        # Multiplication is symmetric, so reuse __mul__.
        return self.__mul__(other)

    def __matmul__(self, other):
        # Python calls __matmul__ for matrix multiplication with the @ operator.
        from .functional import MatMul

        return MatMul().apply(self, as_tensor(other))


def as_tensor(value):
    # Helper used by operators so users can write Tensor + 3 or Tensor * array.
    # If value is already a Tensor, do not wrap it again.
    if isinstance(value, Tensor):
        return value
    # Plain values become non-trainable tensors by default.
    return Tensor(value)


class Parameter(Tensor):
    """A trainable tensor, equivalent to a tiny version of torch.nn.Parameter."""

    def __init__(self, data):
        # Parameters are the numbers a model learns, such as weights and biases.
        # They always require gradients so optimizers can update them.
        super().__init__(data, requires_grad=True)
