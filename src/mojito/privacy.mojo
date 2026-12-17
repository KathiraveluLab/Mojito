from std.collections import List
from std.math import cos, isinf, isnan, log, pi, sqrt
from std.random import randn_float64
from .registry import _splitmix64


fn _l2_norm_f64(values: List[Float32]) -> Float64:
    """L2 norm accumulated in Float64, so large finite values do not overflow."""
    var total: Float64 = 0.0
    for i in range(len(values)):
        var v = Float64(values[i])
        total += v * v
    return sqrt(total)


fn l2_norm(values: List[Float32]) -> Float32:
    """Euclidean (L2) norm of a vector, accumulated in Float64."""
    return Float32(_l2_norm_f64(values))


fn _check_finite(values: List[Float32], who: String) raises:
    for i in range(len(values)):
        if isnan(values[i]) or isinf(values[i]):
            raise Error(who + ": delta contains NaN or Inf")


fn clip_delta(delta: List[Float32], clip_norm: Float32) raises -> List[Float32]:
    """
    Scales delta down so that its L2 norm is at most clip_norm.
    A delta that is already small enough is returned unchanged.
    Raises if the delta contains NaN or Inf.
    """
    if clip_norm <= 0.0:
        raise Error("clip_delta: clip_norm must be positive")
    _check_finite(delta, "clip_delta")
    var out = delta.copy()
    var norm = _l2_norm_f64(delta)
    var limit = Float64(clip_norm)
    if norm > limit:
        var scale = limit / norm
        for i in range(len(out)):
            out[i] = Float32(Float64(out[i]) * scale)
    return out^


fn add_gaussian_noise(delta: List[Float32], stddev: Float32) raises -> List[Float32]:
    """Adds independent Gaussian noise with the given standard deviation to every value."""
    if stddev < 0.0:
        raise Error("add_gaussian_noise: stddev must not be negative")
    var out = delta.copy()
    if stddev == 0.0:
        return out^
    for i in range(len(out)):
        out[i] = out[i] + Float32(randn_float64(0.0, Float64(stddev)))
    return out^


fn add_seeded_gaussian_noise(
    delta: List[Float32], stddev: Float32, mut state: UInt64
) raises -> List[Float32]:
    """Adds Gaussian noise drawn from state, so the same state gives the same noise."""
    if stddev < 0.0:
        raise Error("add_seeded_gaussian_noise: stddev must not be negative")
    var out = delta.copy()
    if stddev == 0.0:
        return out^
    for i in range(len(out)):
        # Box-Muller; u1 is in (0, 1], so log(u1) never sees 0.
        var u1 = Float64((_splitmix64(state) >> 11) + 1) / Float64(1 << 53)
        var u2 = Float64(_splitmix64(state) >> 11) / Float64(1 << 53)
        var z = sqrt(-2.0 * log(u1)) * cos(2.0 * pi * u2)
        out[i] = out[i] + Float32(z * Float64(stddev))
    return out^


fn privatize_delta(
    delta: List[Float32], clip_norm: Float32, noise_multiplier: Float32
) raises -> List[Float32]:
    """
    Clips delta to clip_norm, then adds Gaussian noise with standard deviation
    noise_multiplier * clip_norm.

    This alone is NOT a differential privacy guarantee: there is no privacy
    accounting, and std.random is not cryptographically secure.
    """
    if noise_multiplier < 0.0:
        raise Error("privatize_delta: noise_multiplier must not be negative")
    var clipped = clip_delta(delta, clip_norm)
    return add_gaussian_noise(clipped, noise_multiplier * clip_norm)
