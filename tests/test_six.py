import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train_six import LocalHeadMixAttention, StudentVariant


@pytest.mark.parametrize('width', [16, 32, 48])
@pytest.mark.parametrize('attention', [False, True])
def test_student_output_and_gradients(width, attention):
    student = StudentVariant(width, attention)
    result = student(torch.rand(2, 3, 64, 64))
    assert result.shape == (2, 128, 8, 8)
    result.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())


def test_attention_rejects_unaligned_grid():
    with pytest.raises(ValueError):
        LocalHeadMixAttention()(torch.rand(1, 128, 10, 10))
