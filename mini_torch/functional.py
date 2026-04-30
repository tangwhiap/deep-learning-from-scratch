import numpy as np

from .core import Tensor


def sum_to_shape(grad, shape):
    """Undo NumPy broadcasting by summing broadcasted dimensions."""
    # During the forward pass, NumPy may broadcast a smaller tensor to match a
    # larger tensor. During the backward pass, the gradient must be reduced back
    # to the original smaller shape.
    if grad.shape == shape:
        return grad

    # Add leading 1s so both shapes have the same number of dimensions.
    # Example: shape (3,) becomes target (1, 3) if grad has shape (2, 3).
    target = (1,) * (len(grad.shape) - len(shape)) + shape
    out = grad
    for axis, (grad_dim, target_dim) in enumerate(zip(grad.shape, target)):
        # A target dimension of 1 means the original value was repeated along
        # this axis during broadcasting, so the matching gradients should add.
        if target_dim == 1 and grad_dim != 1:
            out = out.sum(axis=axis, keepdims=True)
        elif grad_dim != target_dim:
            # If neither dimension is 1 and they are not equal, the shapes are
            # incompatible. That means the gradient cannot be safely reduced.
            raise ValueError(f"cannot reduce gradient shape {grad.shape} to {shape}")
    # Remove any leading dimensions we added above and return the exact shape
    # expected by the original input tensor.
    return out.reshape(shape)


class Function:
    """Base class for differentiable operations."""

    def __init__(self):
        # parents are the input tensors that produced the output tensor.
        # backward() will send gradients back to these parents.
        self.parents = tuple()
        # saved stores any values needed later during backward().
        # For example, multiplication needs the original inputs.
        self.saved = {}

    def apply(self, *args, **kwargs):
        # Only Tensor arguments can participate in the autograd graph.
        # Non-tensor arguments, such as axis=None, are settings for the operation.
        tensor_args = tuple(arg for arg in args if isinstance(arg, Tensor))
        # The output needs gradients if at least one tensor input needs gradients.
        requires_grad = any(arg.requires_grad for arg in tensor_args)
        # forward() computes the actual NumPy result. Then we wrap that result
        # back into a Tensor so it can continue through the mini_torch system.
        out = Tensor(self.forward(*args, **kwargs), requires_grad=requires_grad)
        if requires_grad:
            # If gradients are required, attach this Function to the output.
            # This is how the output remembers how it was created.
            out.grad_fn = self
            self.parents = tensor_args
        return out

    def __call__(self, *args, **kwargs):
        # Allow Function objects to be called like ordinary functions.
        return self.apply(*args, **kwargs)


class Add(Function):
    def forward(self, left, right):
        # Save original shapes because addition may use broadcasting.
        self.saved["left_shape"] = left.shape
        self.saved["right_shape"] = right.shape
        # Forward pass: ordinary elementwise addition.
        return left.data + right.data

    def backward(self, grad_upstream):
        # For z = left + right, dz/dleft = 1 and dz/dright = 1.
        # So both inputs receive the upstream gradient, reduced if broadcasting
        # expanded either input during the forward pass.
        return (
            sum_to_shape(grad_upstream, self.saved["left_shape"]),
            sum_to_shape(grad_upstream, self.saved["right_shape"]),
        )


class Neg(Function):
    def forward(self, x):
        # Forward pass: flip the sign of every element.
        return -x.data

    def backward(self, grad_upstream):
        # If z = -x, then dz/dx = -1, so the incoming gradient changes sign.
        return (-grad_upstream,)


class Mul(Function):
    def forward(self, left, right):
        # Multiplication needs the original values during backward:
        # d(left * right)/dleft = right, and d(left * right)/dright = left.
        self.saved["left_data"] = left.data
        self.saved["right_data"] = right.data
        # Save shapes as well because elementwise multiplication can broadcast.
        self.saved["left_shape"] = left.shape
        self.saved["right_shape"] = right.shape
        # Forward pass: elementwise multiplication.
        return left.data * right.data

    def backward(self, grad_upstream):
        # Chain rule: local derivative times upstream gradient.
        left_grad = grad_upstream * self.saved["right_data"]
        right_grad = grad_upstream * self.saved["left_data"]
        # Reduce gradients back to the original input shapes if broadcasting
        # happened in the forward pass.
        return (
            sum_to_shape(left_grad, self.saved["left_shape"]),
            sum_to_shape(right_grad, self.saved["right_shape"]),
        )


class MatMul(Function):
    def forward(self, left, right):
        # Save both input matrices because the backward formulas use them.
        self.saved["left_data"] = left.data
        self.saved["right_data"] = right.data
        # Forward pass: matrix multiplication. In a neural network layer,
        # this is often X @ W.
        return np.matmul(left.data, right.data)

    def backward(self, grad_upstream):
        left = self.saved["left_data"]
        right = self.saved["right_data"]
        # For output = left @ right:
        # gradient w.r.t. left is grad_upstream @ right.T
        # gradient w.r.t. right is left.T @ grad_upstream
        # The transposes make the resulting gradients match the input shapes.
        return np.matmul(grad_upstream, right.T), np.matmul(left.T, grad_upstream)


class Sum(Function):
    def forward(self, x, axis=None, keepdims=False):
        # Save the original shape so backward can expand the scalar or reduced
        # array back to the input shape.
        self.saved["input_shape"] = x.shape
        # axis and keepdims control which dimensions are reduced.
        self.saved["axis"] = axis
        self.saved["keepdims"] = keepdims
        # Forward pass: add values together across the requested axis.
        return x.data.sum(axis=axis, keepdims=keepdims)

    def backward(self, grad_upstream):
        axis = self.saved["axis"]
        keepdims = self.saved["keepdims"]
        grad = grad_upstream
        if axis is not None and not keepdims:
            # If the forward pass removed a dimension, put that dimension back
            # so NumPy broadcasting can copy the gradient across the input shape.
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            # Support negative axis indices by converting them to positive ones.
            axes = tuple(a if a >= 0 else a + len(self.saved["input_shape"]) for a in axes)
            for a in sorted(axes):
                grad = np.expand_dims(grad, axis=a)
        # Every input element contributed equally to the sum, so each input
        # position receives the same upstream gradient.
        return (np.ones(self.saved["input_shape"]) * grad,)


class Reshape(Function):
    def forward(self, x, shape):
        # Reshape changes how we view the same numbers, but not the numbers
        # themselves. Save the old shape so backward can reverse the view change.
        self.saved["input_shape"] = x.shape
        return x.data.reshape(*shape)

    def backward(self, grad_upstream):
        # The gradient contains the same number of values as the output.
        # Put those values back into the input's original shape.
        return (grad_upstream.reshape(self.saved["input_shape"]),)


class ReLUFunction(Function):
    def forward(self, x):
        # ReLU keeps positive values and replaces zero/negative values with 0.
        # The mask remembers which positions were positive during forward.
        self.saved["mask"] = x.data > 0
        return np.maximum(x.data, 0)

    def backward(self, grad_upstream):
        # Gradients pass through positive positions and become 0 elsewhere.
        return (grad_upstream * self.saved["mask"],)


class CrossEntropyLoss(Function):
    def forward(self, logits, target):
        # target contains class indices such as 0, 1, 2. Convert to integers so
        # they can be used for indexing probability rows.
        labels = target.data.astype(np.int64)
        # logits should be a 2D matrix: one row per example, one column per class.
        if logits.data.ndim != 2:
            raise ValueError("cross_entropy expects logits with shape (batch, classes)")
        # labels should be a 1D vector with exactly one label for each row.
        if labels.shape != (logits.shape[0],):
            raise ValueError("cross_entropy expects integer labels with shape (batch,)")

        # Subtracting the row max keeps exp() from overflowing for large logits.
        # This does not change the final softmax probabilities.
        shifted = logits.data - logits.data.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        # Softmax probabilities: each row sums to 1 and represents the model's
        # confidence for each class.
        probs = exp / exp.sum(axis=1, keepdims=True)
        # Pick the probability assigned to the correct class for each example,
        # take -log, then average across the batch.
        losses = -np.log(probs[np.arange(logits.shape[0]), labels])
        # Save probabilities and labels because the backward formula for
        # softmax + cross entropy can be written compactly from them.
        self.saved["probs"] = probs
        self.saved["labels"] = labels
        return losses.mean()

    def backward(self, grad_upstream):
        # Start with the softmax probabilities.
        probs = self.saved["probs"].copy()
        labels = self.saved["labels"]
        batch = labels.shape[0]
        # For the correct class in each row, subtract 1. This gives the gradient
        # of mean cross-entropy loss with respect to the logits.
        probs[np.arange(batch), labels] -= 1.0
        # Divide by batch because forward() returned the mean loss. The target
        # labels are not differentiable, so their gradient is None.
        return probs * (grad_upstream / batch), None


def relu(x):
    # Convenience wrapper so callers can write relu(x) instead of constructing
    # ReLUFunction manually.
    return ReLUFunction().apply(x)


def cross_entropy(logits, target):
    # Convenience wrapper matching common deep-learning APIs.
    return CrossEntropyLoss().apply(logits, target)


def softmax(logits):
    # Softmax is used here for reading predictions, not for training gradients.
    # The loss function above already combines softmax with cross entropy.
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    # Return a Tensor for API consistency, but requires_grad=False because this
    # helper is intended for evaluation and display.
    return Tensor(exp / exp.sum(axis=1, keepdims=True), requires_grad=False)
