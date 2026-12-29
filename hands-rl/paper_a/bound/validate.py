"""Fixed-policy validation shards only. There is no optimization of the sensor here."""

import sys
from pathlib import Path

from motor_fit import job

if __name__ == "__main__":
    assert Path("lock.json").is_file()
    for i in map(int, sys.argv[1:]):
        assert 1 <= i <= 24
        job("hold", i, 6144)
