import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TQDM_DISABLE", "1")

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ANOMALIB = importlib.util.find_spec("anomalib") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")


@pytest.fixture
def v1(tmp_path):
    from visionedge import data, synthetic

    root = synthetic.generate_v1(tmp_path / "synthetic")
    return data.load_folder(root, split_policy="legacy-v1")


@pytest.fixture(scope="session")
def v2_small(tmp_path_factory):
    from visionedge import synthetic

    return synthetic.generate_v2(tmp_path_factory.mktemp("v2") / "synthetic-v2", seed=3, n_train=24,
                                 n_test_good=8, n_test_scratch=8)


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path
