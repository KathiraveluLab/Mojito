from std.collections import List
from std.math import isnan
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from mojito.aggregator import ClientUpdate
from mojito.health import ClientHealth
from mojito.orchestrator import (
    FederatedOrchestrator,
    LocalClientRunner,
    RoundClient,
    RoundConfig,
)
from mojito.registry import ClientRegistry


def _client_data(
    c: Int, n: Int, dim: Int, num_clients: Int, het: Float32
) -> Tuple[List[Float32], List[Float32]]:
    var features = List[Float32](capacity=n * dim)
    var labels = List[Float32](capacity=n)
    var spread: Float32 = 1.0 + het * Float32(c) * 0.15
    var centre: Float32 = Float32(c) - Float32(num_clients - 1) / 2.0
    for i in range(n):
        var y: Float32 = 0.0
        for j in range(dim):
            var x = (Float32((i * 7 + j * 13 + c * 3) % 10) / 10.0 - 0.5) * spread
            var w_true = Float32(j + 1) * 0.1 + het * centre * 0.05
            features.append(x)
            y += x * w_true
        labels.append(y)
    return (features^, labels^)


def _make_registry() raises -> ClientRegistry:
    var registry = ClientRegistry()
    for c in range(5):
        registry.register("client_" + String(c))
    return registry^


def _make_runners() raises -> List[LocalClientRunner]:
    var runners = List[LocalClientRunner](capacity=5)
    for c in range(5):
        var cid = "client_" + String(c)
        var data = _client_data(c, 200, 8, 5, 1.0)
        runners.append(LocalClientRunner(cid, 0.3, data[0].copy(), data[1].copy(), 5, 200))
    return runners^


def test_one_and_three_rounds_match_numpy_reference() raises:
    var expected_r1: List[Float32] = [
        0.07529947, -0.01631286, -0.01452847, 0.09863117,
        0.11820816, 0.01934340, 0.11151181, 0.19396479,
    ]
    var expected_r3: List[Float32] = [
        0.09161596, -0.00542756, 0.05567611, 0.18604738,
        0.25295374, 0.15685529, 0.27231386, 0.39550769,
    ]
    var reg3 = _make_registry()
    var run3 = _make_runners()
    var w3 = List[Float32](length=8, fill=0.0)
    var orch3 = FederatedOrchestrator[LocalClientRunner](w3^)
    var history = orch3.run_rounds(reg3, run3, 3, 5, 5, 42)
    assert_equal(len(history), 3)
    assert_equal(orch3.round_index, 3)
    for j in range(8):
        assert_almost_equal(orch3.weights[j], expected_r3[j], atol=1e-5)
    var reg1 = _make_registry()
    var run1 = _make_runners()
    var w1 = List[Float32](length=8, fill=0.0)
    var orch1 = FederatedOrchestrator[LocalClientRunner](w1^)
    var m1 = orch1.run_round(reg1, run1, RoundConfig(5, 5, 42))
    assert_equal(m1.accepted_count, 5)
    assert_equal(m1.skipped_count, 0)
    for j in range(8):
        assert_almost_equal(orch1.weights[j], expected_r1[j], atol=1e-5)


def test_deterministic_seeding_across_rounds() raises:
    var r_a = _make_registry()
    var c_a = _make_runners()
    var w_a = List[Float32](length=8, fill=0.0)
    var orch_a = FederatedOrchestrator[LocalClientRunner](w_a^)
    var h_a = orch_a.run_rounds(r_a, c_a, 3, 3, 2, 12345)
    var r_b = _make_registry()
    var c_b = _make_runners()
    var w_b = List[Float32](length=8, fill=0.0)
    var orch_b = FederatedOrchestrator[LocalClientRunner](w_b^)
    var h_b = orch_b.run_rounds(r_b, c_b, 3, 3, 2, 12345)
    for j in range(8):
        assert_equal(orch_a.weights[j], orch_b.weights[j])
    for r in range(3):
        assert_equal(len(h_a[r].accepted_client_ids), len(h_b[r].accepted_client_ids))
        for k in range(len(h_a[r].accepted_client_ids)):
            assert_equal(h_a[r].accepted_client_ids[k], h_b[r].accepted_client_ids[k])


struct MockTraitClient(RoundClient, Copyable, Movable):
    var client_id: String
    var delta_val: Float32
    var diverge: Bool

    fn __init__(out self, client_id: String, delta_val: Float32, diverge: Bool = False):
        self.client_id = client_id
        self.delta_val = delta_val
        self.diverge = diverge

    fn id(self) -> String:
        return self.client_id

    fn run_round(mut self, global_weights: List[Float32]) raises -> ClientUpdate:
        var d = List[Float32](capacity=len(global_weights))
        if self.diverge:
            var nan_val = Float32(0.0) / Float32(0.0)
            for _ in range(len(global_weights)):
                d.append(nan_val)
            return ClientUpdate(self.client_id, d^, 10, True)
        for _ in range(len(global_weights)):
            d.append(self.delta_val)
        return ClientUpdate(self.client_id, d^, 10, True)


def test_diverged_client_skipped_and_reported() raises:
    var registry = ClientRegistry()
    registry.register("healthy_1")
    registry.register("healthy_2")
    registry.register("diverged_1")
    var clients = List[MockTraitClient](capacity=3)
    clients.append(MockTraitClient("healthy_1", 0.25, False))
    clients.append(MockTraitClient("healthy_2", 0.75, False))
    clients.append(MockTraitClient("diverged_1", 0.0, True))
    var init_w = List[Float32](length=4, fill=1.0)
    var orch = FederatedOrchestrator[MockTraitClient](init_w^)
    var metrics = orch.run_round(registry, clients, RoundConfig(3, 2, 99))
    assert_equal(metrics.accepted_count, 2)
    assert_equal(metrics.skipped_count, 1)
    assert_equal(metrics.skipped_client_ids[0], "diverged_1")
    for j in range(4):
        assert_false(isnan(orch.weights[j]))
        assert_almost_equal(orch.weights[j], Float32(1.5), atol=1e-6)


def test_blacklisted_excluded_and_response_cap() raises:
    var registry = ClientRegistry()
    registry.register("c0")
    registry.register("c1")
    registry.register("c2")
    registry.blacklist("c2")
    var clients = List[MockTraitClient](capacity=3)
    clients.append(MockTraitClient("c0", 0.1))
    clients.append(MockTraitClient("c1", 0.1))
    clients.append(MockTraitClient("c2", 10.0))
    var init_w = List[Float32](length=2, fill=0.0)
    var orch = FederatedOrchestrator[MockTraitClient](init_w^)
    var history = orch.run_rounds(registry, clients, 3, 2, 1, 7, max_responses=1)
    for r in range(3):
        assert_equal(history[r].selected_count, 2)
        assert_equal(history[r].responded_count, 1)
        assert_equal(history[r].accepted_count, 1)
        assert_equal(history[r].skipped_count, 0)
        assert_equal(len(history[r].capped_client_ids), 1)
        assert_true(history[r].accepted_client_ids[0] != "c2")
        assert_true(history[r].capped_client_ids[0] != "c2")
    assert_almost_equal(orch.weights[0], Float32(0.3), atol=1e-6)
    with assert_raises():
        _ = orch.run_round(registry, clients, RoundConfig(3, 3, 1))


struct FailingTraitClient(RoundClient, Copyable, Movable):
    var client_id: String
    var delta_val: Float32
    var should_raise: Bool
    var fail_flag: Bool
    var extra_len: Int
    var report_as: String

    fn __init__(
        out self,
        client_id: String,
        delta_val: Float32,
        should_raise: Bool = False,
        fail_flag: Bool = False,
        extra_len: Int = 0,
        report_as: String = "",
    ):
        self.client_id = client_id
        self.delta_val = delta_val
        self.should_raise = should_raise
        self.fail_flag = fail_flag
        self.extra_len = extra_len
        self.report_as = report_as if report_as else client_id

    fn id(self) -> String:
        return self.client_id

    fn run_round(mut self, global_weights: List[Float32]) raises -> ClientUpdate:
        if self.should_raise:
            raise Error("simulated client error")
        var d = List[Float32](
            length=len(global_weights) + self.extra_len, fill=self.delta_val
        )
        return ClientUpdate(self.report_as, d^, 10, not self.fail_flag)


def test_raising_client_is_skipped_and_round_completes() raises:
    var registry = ClientRegistry()
    registry.register("ok_1")
    registry.register("ok_2")
    registry.register("bad_1")
    var clients = List[FailingTraitClient](capacity=3)
    clients.append(FailingTraitClient("ok_1", 0.5))
    clients.append(FailingTraitClient("ok_2", 1.5))
    clients.append(FailingTraitClient("bad_1", 0.0, should_raise=True))
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=4, fill=0.0))
    var metrics = orch.run_round(registry, clients, RoundConfig(3, 2, 11))
    assert_equal(metrics.responded_count, 2)
    assert_equal(metrics.accepted_count, 2)
    assert_equal(metrics.skipped_count, 1)
    assert_equal(metrics.skipped_client_ids[0], "bad_1")
    assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)


def test_wrong_length_delta_is_skipped_in_any_order() raises:
    var bad_came_first = False
    for seed in range(10):
        var registry = ClientRegistry()
        registry.register("ok_1")
        registry.register("ok_2")
        registry.register("bad_1")
        if registry.select(3, 2, UInt64(seed))[0] == "bad_1":
            bad_came_first = True
        var clients = List[FailingTraitClient](capacity=3)
        clients.append(FailingTraitClient("ok_1", 0.5))
        clients.append(FailingTraitClient("ok_2", 1.5))
        clients.append(FailingTraitClient("bad_1", 9.0, extra_len=1))
        var orch = FederatedOrchestrator[FailingTraitClient](
            List[Float32](length=4, fill=0.0)
        )
        var metrics = orch.run_round(registry, clients, RoundConfig(3, 2, UInt64(seed)))
        assert_equal(metrics.responded_count, 3)
        assert_equal(metrics.accepted_count, 2)
        assert_equal(metrics.skipped_count, 1)
        assert_equal(metrics.skipped_client_ids[0], "bad_1")
        assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)
    assert_true(bad_came_first)


def test_quorum_counts_accepted_updates_not_raw_responses() raises:
    var registry = ClientRegistry()
    registry.register("ok_1")
    registry.register("fail_1")
    var clients = List[FailingTraitClient](capacity=2)
    clients.append(FailingTraitClient("ok_1", 5.0))
    clients.append(FailingTraitClient("fail_1", 0.0, fail_flag=True))
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=4, fill=1.0))
    var metrics = orch.run_round(registry, clients, RoundConfig(2, 2, 7))
    assert_false(metrics.quorum_met)
    assert_equal(metrics.responded_count, 2)
    assert_equal(metrics.accepted_count, 1)
    assert_equal(metrics.skipped_client_ids[0], "fail_1")
    assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)


def test_missed_quorum_returns_metrics_and_keeps_weights() raises:
    var registry = ClientRegistry()
    registry.register("ok_1")
    registry.register("bad_1")
    registry.register("bad_2")
    var clients = List[FailingTraitClient](capacity=3)
    clients.append(FailingTraitClient("ok_1", 5.0))
    clients.append(FailingTraitClient("bad_1", 0.0, should_raise=True))
    clients.append(FailingTraitClient("bad_2", 0.0, extra_len=1))
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=4, fill=1.0))
    var missed = orch.run_round(registry, clients, RoundConfig(3, 2, 7))
    assert_false(missed.quorum_met)
    assert_equal(missed.accepted_count, 1)
    assert_equal(missed.accepted_client_ids[0], "ok_1")
    assert_equal(missed.skipped_count, 2)
    assert_true("bad_1" in missed.skipped_client_ids)
    assert_true("bad_2" in missed.skipped_client_ids)
    assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)
    assert_equal(orch.round_index, 1)
    var met = orch.run_round(registry, clients, RoundConfig(3, 1, 7))
    assert_true(met.quorum_met)
    assert_equal(met.round_index, 1)
    assert_almost_equal(orch.weights[0], Float32(6.0), atol=1e-6)


def test_round_where_every_client_fails_returns_metrics() raises:
    var registry = ClientRegistry()
    registry.register("raises")
    registry.register("flagged")
    registry.register("wrong_length")
    var clients = List[FailingTraitClient](capacity=3)
    clients.append(FailingTraitClient("raises", 0.0, should_raise=True))
    clients.append(FailingTraitClient("flagged", 0.0, fail_flag=True))
    clients.append(FailingTraitClient("wrong_length", 0.0, extra_len=1))
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=4, fill=1.0))
    var metrics = orch.run_round(registry, clients, RoundConfig(3, 1, 7))
    assert_false(metrics.quorum_met)
    assert_equal(metrics.accepted_count, 0)
    assert_equal(len(metrics.accepted_client_ids), 0)
    assert_equal(metrics.skipped_count, 3)
    assert_true("raises" in metrics.skipped_client_ids)
    assert_true("flagged" in metrics.skipped_client_ids)
    assert_true("wrong_length" in metrics.skipped_client_ids)
    assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)


def _trio(third_raises: Bool) raises -> List[FailingTraitClient]:
    var clients = List[FailingTraitClient](capacity=3)
    clients.append(FailingTraitClient("c0", 1.0))
    clients.append(FailingTraitClient("c1", 1.0))
    clients.append(FailingTraitClient("c2", 1.0, should_raise=third_raises))
    return clients^


def _trio_registry() raises -> ClientRegistry:
    var registry = ClientRegistry()
    for i in range(3):
        registry.register("c" + String(i))
    return registry^


def test_run_rounds_with_health_benches_and_brings_back() raises:
    var registry = _trio_registry()
    var clients = _trio(third_raises=True)
    var health = ClientHealth(2, 2)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    var history = orch.run_rounds(registry, clients, health, 5, 3, 2, 7)
    var expected: List[Int] = [3, 3, 2, 2, 3]
    assert_equal(len(history), 5)
    for r in range(5):
        assert_equal(history[r].selected_count, expected[r])
        assert_true(history[r].quorum_met)
    assert_equal(history[4].skipped_client_ids[0], "c2")


def test_run_rounds_with_health_resets_streak_on_success() raises:
    var registry = _trio_registry()
    var clients = _trio(third_raises=False)
    var health = ClientHealth(2, 5)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    for r in range(3):
        clients[2].should_raise = r != 1
        _ = orch.run_rounds(registry, clients, health, 1, 3, 2, 7)
    assert_true("c2" in registry.active)


def test_run_rounds_with_health_benches_selected_id_not_reported_id() raises:
    var registry = _trio_registry()
    var clients = _trio(third_raises=False)
    clients[2] = FailingTraitClient("c2", 1.0, fail_flag=True, report_as="c0")
    var health = ClientHealth(1, 5)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    var history = orch.run_rounds(registry, clients, health, 1, 3, 2, 7)
    assert_true("c2" in registry.blacklisted)
    assert_true("c0" in registry.active)
    assert_equal(len(history[0].accepted_client_ids), 2)
    assert_true("c0" in history[0].accepted_client_ids)


def test_run_rounds_with_health_never_benches_capped_clients() raises:
    var registry = _trio_registry()
    var clients = _trio(third_raises=False)
    var health = ClientHealth(1, 5)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    var history = orch.run_rounds(
        registry, clients, health, 10, 3, 1, 7, max_responses=1
    )
    var selection_varies = False
    for r in range(10):
        assert_equal(history[r].selected_count, 3)
        assert_equal(len(history[r].capped_client_ids), 2)
        if history[r].accepted_client_ids[0] != history[0].accepted_client_ids[0]:
            selection_varies = True
    assert_true(selection_varies)
    assert_equal(len(registry.blacklisted), 0)


def test_run_rounds_with_health_recovers_when_too_many_are_benched() raises:
    var registry = _trio_registry()
    var clients = _trio(third_raises=True)
    var health = ClientHealth(1, 2)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    var first = orch.run_rounds(registry, clients, health, 1, 3, 3, 7)
    assert_false(first[0].quorum_met)
    assert_true("c2" in registry.blacklisted)

    clients[2].should_raise = False
    var rest = orch.run_rounds(registry, clients, health, 3, 3, 3, 8)
    for r in range(2):
        assert_equal(rest[r].selected_count, 0)
        assert_equal(rest[r].round_index, r + 1)
        assert_false(rest[r].quorum_met)
    assert_equal(rest[2].accepted_count, 3)
    assert_true(rest[2].quorum_met)
    assert_equal(orch.round_index, 4)
    assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)


def test_run_rounds_with_health_raises_when_bench_cannot_help() raises:
    var registry = _trio_registry()
    registry.blacklist("c2")
    var clients = _trio(third_raises=False)
    var health = ClientHealth(1, 1)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    with assert_raises(contains="not enough clients"):
        _ = orch.run_rounds(registry, clients, health, 3, 3, 3, 7)


def test_oversized_update_is_skipped_and_client_benched() raises:
    var registry = ClientRegistry()
    registry.register("c0")
    registry.register("c1")
    registry.register("c2")
    var clients = List[FailingTraitClient]()
    clients.append(FailingTraitClient("c0", 1.0))
    clients.append(FailingTraitClient("c1", 1.0))
    clients.append(FailingTraitClient("c2", 1e37))
    var health = ClientHealth(2, 5)
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=2, fill=0.0))
    var history = orch.run_rounds(
        registry, clients, health, 3, 3, 2, 7, max_delta_norm=10.0
    )
    assert_equal(len(history), 3)
    assert_equal(history[0].skipped_client_ids[0], "c2")
    assert_true("c2" in registry.blacklisted)
    assert_almost_equal(orch.weights[0], 3.0)


def _train_with_wrong_unit_client(max_delta_norm: Float32) raises -> Float32:
    """Three clients learn y = 2x. c2 stores x ten times too large, so its training diverges."""
    var registry = ClientRegistry()
    var clients = List[LocalClientRunner]()
    for i in range(3):
        var unit = Float32(10.0) if i == 2 else Float32(1.0)
        var features: List[Float32] = [1.0 * unit, -1.0 * unit, 0.5 * unit, -0.5 * unit]
        var labels: List[Float32] = [2.0, -2.0, 1.0, -1.0]
        var cid = "c" + String(i)
        registry.register(cid)
        clients.append(LocalClientRunner(cid, 0.1, features^, labels^, 5, 2))
    var health = ClientHealth(2, 50)
    var orch = FederatedOrchestrator[LocalClientRunner](List[Float32](length=1, fill=0.0))
    _ = orch.run_rounds(
        registry, clients, health, 15, 3, 2, 7, max_delta_norm=max_delta_norm
    )
    return orch.weights[0]


def test_max_delta_norm_keeps_diverged_client_out_of_the_model() raises:
    assert_true(abs(_train_with_wrong_unit_client(0.0)) > 1000.0)
    assert_almost_equal(_train_with_wrong_unit_client(5.0), 2.0, atol=1e-2)


def test_round_config_rejects_bad_max_delta_norm() raises:
    with assert_raises(contains="max_delta_norm"):
        _ = RoundConfig(2, 1, 7, max_delta_norm=-1.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
