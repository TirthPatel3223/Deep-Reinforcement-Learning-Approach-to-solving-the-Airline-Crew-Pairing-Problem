import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Real instance data ships next to crew_rl/ (../instanceN/instanceN)
DATA_ROOT = REPO.parent


def instance_dir(n: int) -> Path:
    return DATA_ROOT / f"instance{n}" / f"instance{n}"


@pytest.fixture(scope="session")
def instance1():
    from data.loader import load_instance
    path = instance_dir(1)
    if not path.exists():
        pytest.skip("instance1 data not present")
    return load_instance(path)
