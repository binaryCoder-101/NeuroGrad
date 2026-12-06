import pytest

from neurograd.data import make_circles, make_moons, make_spiral, make_xor, to_signed

MAKERS = [make_moons, make_circles, make_spiral, make_xor]


@pytest.mark.parametrize("maker", MAKERS)
def test_shapes_and_labels(maker):
    X, y = maker(60, seed=1)
    assert len(X) == len(y) == 60
    assert all(len(p) == 2 for p in X)
    assert set(y) <= {0, 1}


@pytest.mark.parametrize("maker", MAKERS)
def test_seed_controls_output(maker):
    assert maker(40, seed=3) == maker(40, seed=3)
    assert maker(40, seed=3) != maker(40, seed=4)


@pytest.mark.parametrize("maker", MAKERS)
def test_odd_sizes(maker):
    X, y = maker(51, seed=0)
    assert len(X) == len(y) == 51


def test_spiral_three_classes():
    X, y = make_spiral(90, n_classes=3)
    assert len(X) == 90
    assert {c: y.count(c) for c in set(y)} == {0: 30, 1: 30, 2: 30}


def test_spiral_needs_two_classes():
    with pytest.raises(ValueError):
        make_spiral(10, n_classes=1)


def test_moons_classes_are_balanced():
    _, y = make_moons(100)
    assert y.count(0) == y.count(1) == 50


def test_to_signed():
    assert to_signed([0, 1, 1]) == [-1.0, 1.0, 1.0]
