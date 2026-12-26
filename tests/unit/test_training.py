import numpy as np

from nndemo.core.data import ring_dataset, to_readings
from nndemo.core.training import TrainingConfig, run_learning_session


def test_dataset_is_balanced_and_fixed():
    X, y = ring_dataset()
    assert X.shape == (16, 2) and y.shape == (16, 1)
    assert y.sum() == 8
    X2, _ = ring_dataset()
    assert np.array_equal(X, X2)
    assert X.min() >= 0 and X.max() <= 1


def test_learning_session_starts_near_chance_and_learns():
    cfg = TrainingConfig()
    session = run_learning_session(cfg)
    assert len(session.snapshots) == cfg.rounds + 1
    assert [s.round for s in session.snapshots] == list(range(cfg.rounds + 1))
    assert session.snapshots[0].accuracy <= 0.6
    assert session.final.accuracy >= 0.9


def test_epoch_history_is_complete_and_matches_final():
    cfg = TrainingConfig()
    session = run_learning_session(cfg)
    assert len(session.epoch_history) == cfg.rounds * cfg.updates_per_round
    last = session.epoch_history[-1]
    assert last["epoch"] == cfg.rounds * cfg.updates_per_round
    assert last["loss"] == session.final.loss
    assert last["accuracy"] == session.final.accuracy


def test_learning_session_is_reproducible():
    a = run_learning_session()
    b = run_learning_session()
    assert a.epoch_history == b.epoch_history
    for sa, sb in zip(a.snapshots, b.snapshots):
        assert sa.loss == sb.loss and sa.accuracy == sb.accuracy
        for (Wa, ba), (Wb, bb) in zip(sa.weights, sb.weights):
            assert np.array_equal(Wa, Wb) and np.array_equal(ba, bb)


def test_readings_in_real_units_match_the_comfort_story():
    X, y = ring_dataset()
    assert np.allclose(to_readings(np.array([[0.5, 0.5]])), [[21.0, 50.0]])
    readings = to_readings(X)
    comfy = y[:, 0] == 1
    temp, hum = readings[:, 0], readings[:, 1]
    in_zone = (temp >= 18) & (temp <= 24) & (hum >= 35) & (hum <= 65)
    assert in_zone[comfy].all()
    assert not in_zone[~comfy].any()
