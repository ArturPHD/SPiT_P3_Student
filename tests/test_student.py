import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spit_student import Student


def test_three_students_train_independently():
    torch.manual_seed(0)
    image = torch.rand(2, 3, 64, 64)
    teacher_target = torch.randn(2, 128, 8, 8)
    students = [Student(width) for width in (4, 8, 12)]
    for student in students:
        prediction = student(image)
        assert prediction.shape == teacher_target.shape
        (prediction - teacher_target).square().mean().backward()
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in student.parameters())
