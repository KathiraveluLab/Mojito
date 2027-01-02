from std.collections import List, Optional
from std.math import isinf, isnan
from .aggregator import AggregationReport, ClientUpdate, FedAvg, apply_update
from .health import ClientHealth
from .local_training import FederatedClient
from .privacy import _l2_norm_f64, add_seeded_gaussian_noise, clip_delta
from .registry import ClientRegistry


struct PrivacyConfig(Copyable, Movable):
    var clip_norm: Float32
    var noise_multiplier: Float32
    var seed: UInt64

    fn __init__(
        out self, clip_norm: Float32, noise_multiplier: Float32, seed: UInt64 = 0
    ) raises:
        if isnan(clip_norm) or isinf(clip_norm):
            raise Error("PrivacyConfig: clip_norm must be finite")
        if clip_norm <= 0.0:
            raise Error("PrivacyConfig: clip_norm must be positive")
        if isnan(noise_multiplier) or isinf(noise_multiplier):
            raise Error("PrivacyConfig: noise_multiplier must be finite")
        if noise_multiplier < 0.0:
            raise Error("PrivacyConfig: noise_multiplier must not be negative")
        if isinf(noise_multiplier * clip_norm):
            raise Error("PrivacyConfig: noise_multiplier * clip_norm must be finite")
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier
        self.seed = seed


fn _fnv1a(text: String) -> UInt64:
    var h: UInt64 = 0xCBF29CE484222325
    for b in text.as_bytes():
        h = (h ^ UInt64(b)) * 0x100000001B3
    return h


trait RoundClient(Copyable, Movable):
    fn id(self) -> String:
        ...

    fn run_round(mut self, global_weights: List[Float32]) raises -> ClientUpdate:
        ...


struct LocalClientRunner(RoundClient, Copyable, Movable):
    var client_id: String
    var learning_rate: Float32
    var features: List[Float32]
    var labels: List[Float32]
    var epochs: Int
    var batch_size: Int
    var privacy: Optional[PrivacyConfig]
    # Per-client state, so a run replays exactly and clients with the same
    # config draw different noise.
    var noise_state: UInt64

    fn __init__(
        out self,
        client_id: String,
        learning_rate: Float32,
        var features: List[Float32],
        var labels: List[Float32],
        epochs: Int,
        batch_size: Int,
        privacy: Optional[PrivacyConfig] = None,
    ) raises:
        if len(client_id) == 0 or epochs < 1 or batch_size < 1 or len(labels) == 0:
            raise Error("LocalClientRunner: invalid configuration")
        if len(features) % len(labels) != 0:
            raise Error("LocalClientRunner: features length must be divisible by labels")
        self.client_id = client_id
        self.learning_rate = learning_rate
        self.features = features^
        self.labels = labels^
        self.epochs = epochs
        self.batch_size = batch_size
        self.privacy = privacy.copy()
        self.noise_state = _fnv1a(client_id)
        if privacy:
            self.noise_state ^= privacy.value().seed

    fn id(self) -> String:
        return self.client_id

    fn run_round(mut self, global_weights: List[Float32]) raises -> ClientUpdate:
        var dim = len(global_weights)
        if len(self.features) != len(self.labels) * dim:
            raise Error("LocalClientRunner: global_weights length mismatch")
        var client = FederatedClient(dim, self.learning_rate)
        client.weights = global_weights.copy()
        _ = client.train_local(self.features, self.labels, self.epochs, self.batch_size)
        if not self.privacy:
            return client.build_update(self.client_id, global_weights, len(self.labels))

        var delta = client.get_parameter_delta(global_weights)
        for i in range(len(delta)):
            if isnan(delta[i]) or isinf(delta[i]):
                return ClientUpdate(self.client_id, List[Float32](), len(self.labels), False)

        var cfg = self.privacy.value().copy()
        var clipped = clip_delta(delta, cfg.clip_norm)
        var priv_delta = add_seeded_gaussian_noise(
            clipped, cfg.noise_multiplier * cfg.clip_norm, self.noise_state
        )
        for i in range(len(priv_delta)):
            if isnan(priv_delta[i]) or isinf(priv_delta[i]):
                return ClientUpdate(self.client_id, List[Float32](), len(self.labels), False)

        return ClientUpdate(self.client_id, priv_delta^, len(self.labels), True)


struct RoundConfig(Copyable, Movable):
    var clients_per_round: Int
    var min_clients: Int
    var round_seed: UInt64
    var max_responses: Int
    # Updates with a larger L2 norm are skipped. 0 means no limit.
    var max_delta_norm: Float32

    fn __init__(
        out self,
        clients_per_round: Int,
        min_clients: Int,
        round_seed: UInt64,
        max_responses: Int = 0,
        max_delta_norm: Float32 = 0.0,
    ) raises:
        if min_clients < 1 or min_clients > clients_per_round or max_responses < 0:
            raise Error("RoundConfig: invalid selection or response bounds")
        if isnan(max_delta_norm) or isinf(max_delta_norm) or max_delta_norm < 0.0:
            raise Error("RoundConfig: max_delta_norm must be finite and not negative")
        self.clients_per_round = clients_per_round
        self.min_clients = min_clients
        self.round_seed = round_seed
        self.max_responses = max_responses
        self.max_delta_norm = max_delta_norm


struct RoundMetrics(Copyable, Movable):
    var round_index: Int
    var selected_count: Int
    var responded_count: Int
    var accepted_count: Int
    var skipped_count: Int
    var accepted_client_ids: List[String]
    var skipped_client_ids: List[String]
    var capped_client_ids: List[String]
    var quorum_met: Bool

    fn __init__(
        out self,
        round_index: Int,
        selected_count: Int,
        responded_count: Int,
        accepted_count: Int,
        skipped_count: Int,
        var accepted_client_ids: List[String],
        var skipped_client_ids: List[String],
        var capped_client_ids: List[String] = List[String](),
        quorum_met: Bool = True,
    ):
        self.round_index = round_index
        self.selected_count = selected_count
        self.responded_count = responded_count
        self.accepted_count = accepted_count
        self.skipped_count = skipped_count
        self.accepted_client_ids = accepted_client_ids^
        self.skipped_client_ids = skipped_client_ids^
        self.capped_client_ids = capped_client_ids^
        self.quorum_met = quorum_met


fn _find_client_index[C: RoundClient](clients: List[C], client_id: String) -> Int:
    for i in range(len(clients)):
        if clients[i].id() == client_id:
            return i
    return -1


struct FederatedOrchestrator[C: RoundClient](Movable):
    var weights: List[Float32]
    var round_index: Int

    fn __init__(out self, var initial_weights: List[Float32]) raises:
        if len(initial_weights) == 0:
            raise Error("FederatedOrchestrator: initial_weights cannot be empty")
        self.weights = initial_weights^
        self.round_index = 0

    fn run_round(
        mut self,
        mut registry: ClientRegistry,
        mut clients: List[Self.C],
        config: RoundConfig,
    ) raises -> RoundMetrics:
        var selected_ids = registry.select(
            config.clients_per_round, config.min_clients, config.round_seed
        )
        var selected_count = len(selected_ids)
        var limit = selected_count
        if config.max_responses > 0 and config.max_responses < limit:
            limit = config.max_responses
        var updates = List[ClientUpdate](capacity=limit)
        var pre_skipped = List[String]()
        var capped_ids = List[String]()
        var responded = 0
        for i in range(selected_count):
            var cid = selected_ids[i]
            if i >= limit:
                capped_ids.append(cid)
                continue
            var idx = _find_client_index(clients, cid)
            if idx == -1:
                pre_skipped.append(cid)
                continue
            try:
                var update = clients[idx].run_round(self.weights)
                update.client_id = cid
                responded += 1
                if update.success and len(update.delta) != len(self.weights):
                    pre_skipped.append(cid)
                elif (
                    update.success
                    and config.max_delta_norm > 0.0
                    and _l2_norm_f64(update.delta) > Float64(config.max_delta_norm)
                ):
                    pre_skipped.append(cid)
                else:
                    updates.append(update^)
            except:
                pre_skipped.append(cid)
        var report: AggregationReport
        try:
            report = FedAvg().aggregate_with_report(updates)
        except:
            var failed = List[String](capacity=len(updates))
            for i in range(len(updates)):
                failed.append(updates[i].client_id)
            report = AggregationReport(List[Float32](), 0, len(updates), failed^)
        var quorum_met = report.accepted_count >= config.min_clients
        if quorum_met:
            apply_update(self.weights, report.delta)
        var skipped_ids = List[String]()
        for i in range(len(pre_skipped)):
            skipped_ids.append(pre_skipped[i])
        for i in range(len(report.skipped_client_ids)):
            skipped_ids.append(report.skipped_client_ids[i])
        var accepted_ids = List[String](capacity=report.accepted_count)
        for i in range(len(updates)):
            var cid = updates[i].client_id
            var skip = False
            for j in range(len(report.skipped_client_ids)):
                if report.skipped_client_ids[j] == cid:
                    skip = True
                    break
            if not skip:
                accepted_ids.append(cid)
        var r_idx = self.round_index
        self.round_index += 1
        return RoundMetrics(
            r_idx,
            selected_count,
            responded,
            report.accepted_count,
            len(skipped_ids),
            accepted_ids^,
            skipped_ids^,
            capped_ids^,
            quorum_met,
        )

    fn run_rounds(
        mut self,
        mut registry: ClientRegistry,
        mut clients: List[Self.C],
        num_rounds: Int,
        clients_per_round: Int,
        min_clients: Int,
        base_seed: UInt64,
        max_responses: Int = 0,
        max_delta_norm: Float32 = 0.0,
    ) raises -> List[RoundMetrics]:
        if num_rounds < 1:
            raise Error("FederatedOrchestrator: num_rounds must be >= 1")
        var history = List[RoundMetrics](capacity=num_rounds)
        for r in range(num_rounds):
            var cfg = RoundConfig(
                clients_per_round,
                min_clients,
                base_seed + UInt64(r),
                max_responses,
                max_delta_norm,
            )
            history.append(self.run_round(registry, clients, cfg))
        return history^

    fn run_rounds(
        mut self,
        mut registry: ClientRegistry,
        mut clients: List[Self.C],
        mut health: ClientHealth,
        num_rounds: Int,
        clients_per_round: Int,
        min_clients: Int,
        base_seed: UInt64,
        max_responses: Int = 0,
        max_delta_norm: Float32 = 0.0,
    ) raises -> List[RoundMetrics]:
        if num_rounds < 1:
            raise Error("FederatedOrchestrator: num_rounds must be >= 1")
        var history = List[RoundMetrics](capacity=num_rounds)
        for r in range(num_rounds):
            var cfg = RoundConfig(
                clients_per_round,
                min_clients,
                base_seed + UInt64(r),
                max_responses,
                max_delta_norm,
            )
            var reachable = len(registry.active)
            for cid in health.benched.keys():
                if cid in registry.blacklisted:
                    reachable += 1
            var metrics: RoundMetrics
            if len(registry.active) < min_clients and reachable >= min_clients:
                metrics = RoundMetrics(
                    self.round_index,
                    0,
                    0,
                    0,
                    0,
                    List[String](),
                    List[String](),
                    quorum_met=False,
                )
                self.round_index += 1
            else:
                metrics = self.run_round(registry, clients, cfg)
            health.record_round(
                registry, metrics.accepted_client_ids, metrics.skipped_client_ids
            )
            history.append(metrics^)
        return history^
