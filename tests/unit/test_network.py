import numpy as np
import pytest

from nndemo.core.network import DenseLayer, Network


def test_forward_shapes():
    net = Network.init([2, 4, 1], np.random.default_rng(0))
    out = net.forward(np.zeros((5, 2)))
    assert out.shape == (5, 1)
    trace = net.forward_trace(np.zeros((5, 2)))
    assert [t.shape for t in trace] == [(5, 2), (5, 4), (5, 1)]


def test_mismatched_layer_sizes_rejected():
    a = DenseLayer(np.zeros((2, 3)), np.zeros(3))
    b = DenseLayer(np.zeros((4, 1)), np.zeros(1))
    with pytest.raises(ValueError):
        Network([a, b])


def test_bad_bias_shape_rejected():
    with pytest.raises(ValueError):
        DenseLayer(np.zeros((2, 3)), np.zeros(2))


def test_more_than_six_neurons_rejected():
    with pytest.raises(ValueError):
        DenseLayer(np.zeros((2, 7)), np.zeros(7))


@pytest.mark.parametrize(
    "sizes, hidden, deep",
    [([2, 1], 0, False), ([2, 4, 1], 1, False), ([2, 4, 4, 1], 2, True), ([2, 4, 4, 4, 1], 3, True)],
)
def test_hidden_layer_count_and_is_deep(sizes, hidden, deep):
    net = Network.init(sizes, np.random.default_rng(0))
    assert net.hidden_layer_count == hidden
    assert net.is_deep is deep
    assert net.layer_sizes == sizes


def test_init_is_reproducible_for_same_seed():
    a = Network.init([2, 4, 1], np.random.default_rng(7)).get_params()
    b = Network.init([2, 4, 1], np.random.default_rng(7)).get_params()
    for (Wa, ba), (Wb, bb) in zip(a, b):
        assert np.array_equal(Wa, Wb) and np.array_equal(ba, bb)


def test_worked_example_matches_hand_calculation():
    """The exact numbers shown in the Math segment, worked out by hand."""
    from nndemo import config
    from nndemo.core.network import neuron_output

    result = neuron_output(np.array(config.WORKED_INPUTS), np.array(config.WORKED_WEIGHTS),
                           config.WORKED_BIAS)
    # 0.5 x 0.4 = 0.20 and 0.8 x -0.2 = -0.16
    assert np.allclose(result["products"], [0.20, -0.16])
    # 0.20 + (-0.16) = 0.04
    assert np.isclose(result["weighted_sum"], 0.04)
    # 0.04 + 0.3 = 0.34
    assert np.isclose(result["with_bias"], 0.34)
    # sigmoid(0.34) = 1 / (1 + e^-0.34) = 0.584...; shown rounded as 0.58
    assert round(result["output"], 2) == 0.58
