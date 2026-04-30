import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from mini_torch import Linear, Module, ReLU, SGD, Tensor, cross_entropy, relu


def test_add_backward_with_broadcast():
    x = Tensor(np.ones((3, 2)), requires_grad=True)
    b = Tensor(np.array([2.0, 3.0]), requires_grad=True)

    y = (x + b).sum()
    y.backward()

    np.testing.assert_allclose(x.grad, np.ones((3, 2)))
    np.testing.assert_allclose(b.grad, np.array([3.0, 3.0]))


def test_mul_backward():
    x_data = np.array([1.0, 2.0, 3.0])
    y_data = np.array([4.0, 5.0, 6.0])
    x = Tensor(x_data, requires_grad=True)
    y = Tensor(y_data, requires_grad=True)

    (x * y).sum().backward()

    np.testing.assert_allclose(x.grad, y_data)
    np.testing.assert_allclose(y.grad, x_data)


def test_matmul_backward():
    rng = np.random.default_rng(0)
    a_data = rng.normal(size=(3, 4))
    b_data = rng.normal(size=(4, 5))
    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)

    c = a @ b
    c.sum().backward()

    np.testing.assert_allclose(a.grad, np.ones_like(c.data) @ b_data.T)
    np.testing.assert_allclose(b.grad, a_data.T @ np.ones_like(c.data))


def test_relu_backward():
    x = Tensor(np.array([-1.0, 0.0, 2.0]), requires_grad=True)

    relu(x).sum().backward()

    np.testing.assert_allclose(x.grad, np.array([0.0, 0.0, 1.0]))


def test_reshape_backward():
    x = Tensor(np.arange(6.0).reshape(2, 3), requires_grad=True)

    x.reshape(3, 2).sum().backward()

    np.testing.assert_allclose(x.grad, np.ones((2, 3)))


def test_cross_entropy_matches_torch():
    torch = pytest.importorskip("torch")
    logits_data = np.array([[2.0, 0.5, -1.0], [0.1, 1.2, 0.3]], dtype=np.float64)
    target_data = np.array([0, 1])

    logits = Tensor(logits_data, requires_grad=True)
    target = Tensor(target_data)
    loss = cross_entropy(logits, target)
    loss.backward()

    torch_logits = torch.tensor(logits_data, dtype=torch.float64, requires_grad=True)
    torch_target = torch.tensor(target_data, dtype=torch.long)
    torch_loss = torch.nn.functional.cross_entropy(torch_logits, torch_target)
    torch_loss.backward()

    np.testing.assert_allclose(loss.data, torch_loss.detach().numpy())
    np.testing.assert_allclose(logits.grad, torch_logits.grad.detach().numpy())


def test_module_parameters_are_recursive():
    class TinyModel(Module):
        def __init__(self):
            self.layer1 = Linear(2, 3)
            self.activation = ReLU()
            self.layer2 = Linear(3, 1)

        def forward(self, x):
            return self.layer2(self.activation(self.layer1(x)))

    model = TinyModel()

    assert len(model.parameters()) == 4


def test_sgd_zero_grad_and_step():
    p = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    loss = (p * p).sum()
    loss.backward()
    optimizer = SGD([p], lr=0.1)

    optimizer.step()
    np.testing.assert_allclose(p.data, np.array([0.8, 1.6]))

    optimizer.zero_grad()
    np.testing.assert_allclose(p.grad, np.zeros(2))
