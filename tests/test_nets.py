import numpy as np
import pytest
import torch

from embercast.nets import Net, Scaler, predict, train

USABLE = np.ones((9, 9), bool)


def cells_that_react(kernel):
    """Change the centre cell on day 0. Which (day, row, col) predictions move?"""
    torch.manual_seed(0)
    net = Net(2, kernel).to("cpu").eval()
    x = torch.randn(2, 2, 9, 9)
    changed = x.clone()
    changed[0, :, 4, 4] += 5
    with torch.no_grad():
        return (net(x) != net(changed)).numpy()


def test_cell_net_sees_one_cell_and_map_net_sees_neighbours():
    alone, around = cells_that_react(1), cells_that_react(3)
    assert alone[0, 4, 4] and alone.sum() == 1
    assert around[0, 4, 5] and around.sum() > 9


@pytest.mark.parametrize("kernel", [1, 3])
def test_days_do_not_mix(kernel):
    assert not cells_that_react(kernel)[1].any()


def test_only_the_map_net_learns_from_a_neighbour():
    """Fires follow the input of the cell to the west, which only a 3x3 filter can see."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 1, 9, 9)).astype("float32")
    y = (np.roll(x[:, 0], 1, axis=2) > 0.5).astype("float32")
    inner = np.zeros((9, 9), bool)
    inner[:, 1:] = True
    error = {}
    for kernel in (1, 3):
        net, _ = train(x[:200], y[:200], inner, kernel, epochs=8)
        error[kernel] = ((predict(net, x[200:], inner) - y[200:][:, inner]) ** 2).mean()
    assert error[3] < 0.5 * error[1]


def test_scaler_uses_only_what_it_was_fitted_on_and_fills_gaps():
    x = np.random.default_rng(0).normal(3, 2, (50, 1, 9, 9)).astype("float32")
    scale = Scaler().fit(x[:40], USABLE)
    x[45, 0, 0, 0] = np.nan
    z = scale(x, USABLE)
    assert abs(z[:40].mean()) < 0.01 and z[45, 0, 0, 0] == 0
