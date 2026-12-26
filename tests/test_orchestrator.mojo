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

    fn __init__(
        out self,
        client_id: String,
        delta_val: Float32,
        should_raise: Bool = False,
        fail_flag: Bool = False,
    ):
        self.client_id = client_id
        self.delta_val = delta_val
        self.should_raise = should_raise
        self.fail_flag = fail_flag

    fn id(self) -> String:
        return self.client_id

    fn run_round(mut self, global_weights: List[Float32]) raises -> ClientUpdate:
        if self.should_raise:
            raise Error("simulated client error")
        var d = List[Float32](length=len(global_weights), fill=self.delta_val)
        return ClientUpdate(self.client_id, d^, 10, not self.fail_flag)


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


def test_quorum_counts_accepted_updates_not_raw_responses() raises:
    var registry = ClientRegistry()
    registry.register("ok_1")
    registry.register("fail_1")
    var clients = List[FailingTraitClient](capacity=2)
    clients.append(FailingTraitClient("ok_1", 5.0))
    clients.append(FailingTraitClient("fail_1", 0.0, fail_flag=True))
    var orch = FederatedOrchestrator[FailingTraitClient](List[Float32](length=4, fill=1.0))
    with assert_raises():
        _ = orch.run_round(registry, clients, RoundConfig(2, 2, 7))
    assert_almost_equal(orch.weights[0], Float32(1.0), atol=1e-6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
