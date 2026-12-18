import pytest

from experiments.concurrency.cpu_bound import count_primes, run_once


def test_half_open_ranges_and_squares():
    assert count_primes(-3, 2) == 0
    assert count_primes(2, 3) == 1
    assert count_primes(4, 5) == 0
    assert count_primes(49, 50) == 0


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_uneven_partition(workers):
    _, counts = run_once(workers, limit=101)
    assert sum(counts) == 25
    assert counts == [count_primes(i * 101 // 16, (i + 1) * 101 // 16) for i in range(16)]
