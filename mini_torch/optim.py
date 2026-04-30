class SGD:
    """Stochastic gradient descent for mini_torch Parameters."""

    def __init__(self, params, lr=0.1):
        # Store parameters as a list so we can iterate over them multiple times.
        # params usually comes from model.parameters().
        self.params = list(params)
        # lr is the learning rate. It controls how large each update step is.
        self.lr = lr

    def zero_grad(self):
        # Before computing gradients for a new batch, clear the previous batch's
        # gradients. Otherwise gradients would accumulate across batches.
        for param in self.params:
            param.zero_grad()

    def step(self):
        # Apply one gradient descent update to every parameter.
        for param in self.params:
            # Some parameters might not receive a gradient in unusual graphs.
            # Skip those instead of trying to update with None.
            if param.grad is not None:
                # Gradient descent rule:
                # new_value = old_value - learning_rate * gradient
                # Subtracting moves the parameter in the direction that should
                # reduce the loss for the current batch.
                param.data -= self.lr * param.grad
