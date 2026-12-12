from std.collections import List
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_raises
from mojito_local_training import FederatedClient


def _make_dummy_batch(size: Int) -> Tuple[List[Float32], List[Float32]]:
    var features = List[Float32](capacity=size)
    features.resize(size, 1.0)
    var labels = List[Float32](capacity=1)
    labels.append(0.0)
    return (features^, labels^)


def test_local_train_step_non_aligned_sizes() raises:
    var sizes: List[Int] = [0, 5, 13, 1024]
    for idx in range(len(sizes)):
        var n = sizes[idx]
        var client = FederatedClient(n, 0.01)
        var initial_weights = client.weights.copy()
        var batch = _make_dummy_batch(n)

        client.local_train_step(batch[0], batch[1])
        var delta = client.get_parameter_delta(initial_weights)

        assert_equal(len(delta), n)
        for i in range(n):
            assert_almost_equal(delta[i], Float32(-0.00001), atol=1e-7)


def test_get_parameter_delta_multi_round() raises:
    var client = FederatedClient(13, 0.02)
    var initial_weights = client.weights.copy()
    var batch = _make_dummy_batch(13)

    for _ in range(5):
        client.local_train_step(batch[0], batch[1])

    var delta = client.get_parameter_delta(initial_weights)
    assert_equal(len(delta), 13)
    for i in range(13):
        assert_almost_equal(delta[i], Float32(-0.0001), atol=1e-7)


def test_get_parameter_delta_per_index() raises:
    var n = 21
    var client = FederatedClient(n, 0.01)
    var snapshot = List[Float32](capacity=n)
    for i in range(n):
        snapshot.append(Float32(i))
        client.weights[i] = Float32(3 * i)

    var delta = client.get_parameter_delta(snapshot)
    assert_equal(len(delta), n)
    for i in range(n):
        assert_almost_equal(delta[i], Float32(2 * i))


def test_get_parameter_delta_length_mismatch_raises() raises:
    var client = FederatedClient(16, 0.01)
    var wrong_snapshot = List[Float32](capacity=15)
    wrong_snapshot.resize(15, 0.01)

    with assert_raises(contains="length mismatch"):
        _ = client.get_parameter_delta(wrong_snapshot)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
