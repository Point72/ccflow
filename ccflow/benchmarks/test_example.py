"""Example benchmarks.

`make benchmark` runs every case in this suite. `make benchmark-ci` runs only
the cases marked `ci` so the quick run stays fast, while the larger cases
marked `full` are picked up by the complete sweep.
"""

import pytest

# installed wheels are tested with plain pytest, which cannot run these cases
pytest.importorskip("pytest_benchmark")


@pytest.mark.parametrize(
    "size",
    [
        pytest.param(1_000, marks=pytest.mark.ci, id="small"),
        pytest.param(100_000, marks=pytest.mark.full, id="large"),
    ],
)
def test_sort(benchmark, size):
    payload = list(range(size, 0, -1))
    benchmark(sorted, payload)
