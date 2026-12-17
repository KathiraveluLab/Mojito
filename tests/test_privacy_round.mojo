from std.math import sqrt
from std.random import seed
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true
from mojito import (
    ClientRegistry,
    FederatedOrchestrator,
    LocalClientRunner,
    PrivacyConfig,
    RoundConfig,
    add_seeded_gaussian_noise,
    l2_norm,
)


fn _make_data() -> Tuple[List[Float32], List[Float32]]:
    var features: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var labels: List[Float32] = [10.0, 20.0]
    return Tuple(features^, labels^)


def test_privacy_config_validation() raises:
    with assert_raises():
        _ = PrivacyConfig(0.0, 0.1)
    with assert_raises():
        _ = PrivacyConfig(-1.0, 0.1)
    with assert_raises():
        _ = PrivacyConfig(1.0, -0.1)
    var ok = PrivacyConfig(1.0, 0.0)
    assert_almost_equal(ok.clip_norm, 1.0, atol=1e-6)
    assert_almost_equal(ok.noise_multiplier, 0.0, atol=1e-6)


def test_local_runner_clips_delta_with_zero_noise() raises:
    var data = _make_data()
    var f1 = data[0].copy()
    var l1 = data[1].copy()
    var plain = LocalClientRunner("c1", 0.05, f1^, l1^, 3, 2)

    var f2 = data[0].copy()
    var l2 = data[1].copy()
    var priv = LocalClientRunner(
        "c1", 0.05, f2^, l2^, 3, 2, PrivacyConfig(0.05, 0.0)
    )

    var w: List[Float32] = [0.0, 0.0]
    var u_plain = plain.run_round(w)
    var u_priv = priv.run_round(w)

    assert_true(u_plain.success)
    assert_true(u_priv.success)
    assert_true(l2_norm(u_plain.delta) > 0.05)
    assert_almost_equal(l2_norm(u_priv.delta), 0.05, atol=1e-5)


def test_local_runner_deterministic_with_seed() raises:
    var data = _make_data()
    var f1 = data[0].copy()
    var l1 = data[1].copy()
    var r1 = LocalClientRunner("c1", 0.05, f1^, l1^, 2, 2, PrivacyConfig(0.5, 0.2))

    var f2 = data[0].copy()
    var l2 = data[1].copy()
    var r2 = LocalClientRunner("c1", 0.05, f2^, l2^, 2, 2, PrivacyConfig(0.5, 0.2))

    var w: List[Float32] = [0.0, 0.0]
    seed(42)
    var u1 = r1.run_round(w)
    seed(42)
    var u2 = r2.run_round(w)

    assert_true(u1.success)
    assert_true(u2.success)
    assert_equal(len(u1.delta), len(u2.delta))
    for i in range(len(u1.delta)):
        assert_almost_equal(u1.delta[i], u2.delta[i], atol=1e-6)


def test_diverged_client_marked_failed_before_privacy() raises:
    var data = _make_data()
    var f = data[0].copy()
    var l = data[1].copy()
    var runner = LocalClientRunner(
        "bad-client", 1e30, f^, l^, 5, 2, PrivacyConfig(1.0, 0.1)
    )
    var w: List[Float32] = [1.0, 1.0]
    var upd = runner.run_round(w)
    assert_false(upd.success)
    assert_equal(len(upd.delta), 0)


def test_orchestrator_end_to_end_with_private_runners() raises:
    var reg = ClientRegistry()
    reg.register("c1")
    reg.register("c2")

    var clients = List[LocalClientRunner]()
    var d1 = _make_data()
    var f1 = d1[0].copy()
    var l1 = d1[1].copy()
    clients.append(LocalClientRunner("c1", 0.02, f1^, l1^, 2, 2, PrivacyConfig(0.5, 0.05)))

    var d2 = _make_data()
    var f2 = d2[0].copy()
    var l2 = d2[1].copy()
    clients.append(LocalClientRunner("c2", 0.02, f2^, l2^, 2, 2, PrivacyConfig(0.5, 0.05)))

    var init_w: List[Float32] = [0.0, 0.0]
    var orch = FederatedOrchestrator[LocalClientRunner](init_w^)
    seed(7)
    var metrics = orch.run_round(reg, clients, RoundConfig(2, 2, 123))

    assert_equal(metrics.accepted_count, 2)
    assert_equal(metrics.skipped_count, 0)
    assert_equal(orch.round_index, 1)


def _run_private_rounds(config: PrivacyConfig, base_seed: UInt64) raises -> List[Float32]:
    var reg = ClientRegistry()
    var clients = List[LocalClientRunner]()
    for i in range(3):
        var cid = "c" + String(i)
        reg.register(cid)
        var data = _make_data()
        clients.append(
            LocalClientRunner(cid, 0.02, data[0].copy(), data[1].copy(), 2, 2, config.copy())
        )
    var init_w: List[Float32] = [0.0, 0.0]
    var orch = FederatedOrchestrator[LocalClientRunner](init_w^)
    _ = orch.run_rounds(reg, clients, 3, 2, 1, base_seed)
    return orch.weights.copy()


def test_same_seed_replays_private_rounds() raises:
    var a = _run_private_rounds(PrivacyConfig(0.5, 0.5), 11)
    var b = _run_private_rounds(PrivacyConfig(0.5, 0.5), 11)
    for i in range(len(a)):
        assert_equal(a[i], b[i])


def test_global_seed_does_not_change_private_rounds() raises:
    seed(1)
    var a = _run_private_rounds(PrivacyConfig(0.5, 0.5, 3), 11)
    seed(999)
    var b = _run_private_rounds(PrivacyConfig(0.5, 0.5, 3), 11)
    for i in range(len(a)):
        assert_equal(a[i], b[i])


def test_different_privacy_seeds_give_different_weights() raises:
    var a = _run_private_rounds(PrivacyConfig(0.5, 0.5, 1), 11)
    var b = _run_private_rounds(PrivacyConfig(0.5, 0.5, 2), 11)
    assert_true(a[0] != b[0] or a[1] != b[1])


def test_clients_with_same_config_get_different_noise() raises:
    var d1 = _make_data()
    var d2 = _make_data()
    var r1 = LocalClientRunner("c1", 0.05, d1[0].copy(), d1[1].copy(), 2, 2, PrivacyConfig(0.5, 0.5, 7))
    var r2 = LocalClientRunner("c2", 0.05, d2[0].copy(), d2[1].copy(), 2, 2, PrivacyConfig(0.5, 0.5, 7))
    var w: List[Float32] = [0.0, 0.0]
    var u1 = r1.run_round(w)
    var u2 = r2.run_round(w)
    assert_true(u1.delta[0] != u2.delta[0] or u1.delta[1] != u2.delta[1])


def test_runner_noise_changes_between_rounds() raises:
    var d = _make_data()
    var runner = LocalClientRunner("c1", 0.05, d[0].copy(), d[1].copy(), 2, 2, PrivacyConfig(0.5, 0.5))
    var w: List[Float32] = [0.0, 0.0]
    var first = runner.run_round(w)
    var second = runner.run_round(w)
    assert_true(first.delta[0] != second.delta[0] or first.delta[1] != second.delta[1])


def test_seeded_noise_has_expected_mean_and_stddev() raises:
    var n = 20000
    var zeros = List[Float32](capacity=n)
    zeros.resize(n, 0.0)
    var state: UInt64 = 123
    var noise = add_seeded_gaussian_noise(zeros, 2.0, state)
    var total: Float64 = 0.0
    for i in range(n):
        total += Float64(noise[i])
    var mean = total / Float64(n)
    var sq: Float64 = 0.0
    for i in range(n):
        sq += (Float64(noise[i]) - mean) ** 2
    assert_almost_equal(mean, 0.0, atol=0.05)
    assert_almost_equal(sqrt(sq / Float64(n)), 2.0, atol=0.06)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
