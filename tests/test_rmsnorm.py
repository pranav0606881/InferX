import math

import torch

from app.rmsnorm import rms_norm


def test_per_token_scaling_and_zero_vector():
    x = torch.tensor([[[3., 4.], [0., 0.]], [[-4., 3.], [1., 1.]]])
    weight = torch.tensor([2., 0.5])
    eps = 1e-6
    a = math.sqrt(12.5 + eps)
    b = math.sqrt(1 + eps)
    expected = torch.tensor([[[6/a, 2/a], [0., 0.]], [[-8/a, 1.5/a], [2/b, 0.5/b]]])
    torch.testing.assert_close(rms_norm(x, weight, eps), expected)


def test_small_values_use_epsilon_inside_root():
    x = torch.tensor([[0.001]])
    expected = torch.tensor([[1 / math.sqrt(2)]])
    torch.testing.assert_close(rms_norm(x, torch.ones(1), 1e-6), expected)


def test_half_precision_squares_in_float32():
    x = torch.tensor([[300., -300.]], dtype=torch.float16)
    result = rms_norm(x, torch.ones_like(x[0]), 1e-6)
    torch.testing.assert_close(result, x.sign())
