"""共享测试夹具。"""

import sys
from pathlib import Path

import pytest

# 确保 src 可导入
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from toefl_ml.data.dataset import prepare_cohort_data, prepare_personal_data  # noqa: E402


@pytest.fixture(scope="session")
def cohort_small():
    return prepare_cohort_data(n_students=300, seed=1)


@pytest.fixture(scope="session")
def cohort_medium():
    return prepare_cohort_data(n_students=800, seed=2)


@pytest.fixture(scope="session")
def personal_demo():
    return prepare_personal_data(seed=7)
