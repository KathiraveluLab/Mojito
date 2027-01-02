from std.collections import List
from std.math import isinf, isnan

from .aggregator import ClientUpdate


struct FederatedClient:
    """A pure Mojo implementation of a Federated Learning client.

    Following the Mojito principle: 'Execution comes to you. Data does not leave you.'
    """
    var weights: List[Float32]
    var learning_rate: Float32
    var momentum: Float32

    fn __init__(out self, size: Int, lr: Float32):
        self.weights = List[Float32](capacity=size)
        # Initialize weights with some default or random values (simplified)
        for _ in range(size):
            self.weights.append(0.01)
        self.learning_rate = lr
        self.momentum = 0.9

    fn local_train_step(mut self, features: List[Float32], labels: List[Float32]):
        """
        Performs a single local training step using SIMD-optimized operations.
        In a real scenario, this would involve backpropagation kernels.
        """
        print("Executing local training step on hardware-local data...")

        # Example of a vectorized weight update (Simplified placeholder logic)
        # This demonstrates how Mojo targets SIMD units directly
        var n = len(self.weights)
        var step = self.learning_rate * 0.001
        var ptr = self.weights.unsafe_ptr()
        # Process full chunks of 8 with SIMD, then the remainder one by one,
        # so the loop never reads or writes past the end of the weights.
        var simd_end = n - (n % 8)
        for i in range(0, simd_end, 8):
            ptr.store[8](i, ptr.load[8](i) - step)
        for i in range(simd_end, n):
            self.weights[i] -= step

    fn get_parameter_delta(self, original_weights: List[Float32]) raises -> List[Float32]:
        """
        Calculates the delta (w_new - w_old) to be sent back to the orchestrator.
        This is the ONLY data that leaves the local environment.
        """
        var n = len(self.weights)
        if len(original_weights) != n:
            raise Error(
                "Weight length mismatch: expected "
                + String(n)
                + ", got "
                + String(len(original_weights))
            )

        var delta = List[Float32](capacity=n)
        delta.resize(n, 0.0)

        var curr_ptr = self.weights.unsafe_ptr()
        var orig_ptr = original_weights.unsafe_ptr()
        var out_ptr = delta.unsafe_ptr()

        var simd_end = n - (n % 8)
        for i in range(0, simd_end, 8):
            out_ptr.store[8](i, curr_ptr.load[8](i) - orig_ptr.load[8](i))
        for i in range(simd_end, n):
            delta[i] = self.weights[i] - original_weights[i]

        return delta^

    fn _batch_step(
        mut self,
        features: List[Float32],
        labels: List[Float32],
        start: Int,
        count: Int,
        dim: Int,
        mut grad: List[Float32],
    ) -> Float32:
        """
        One gradient-descent step on a linear model with squared loss, using the
        examples start .. start + count - 1. Returns the sum of squared errors
        before the update.
        """
        var simd_end = dim - (dim % 8)
        var w_ptr = self.weights.unsafe_ptr()
        var f_ptr = features.unsafe_ptr()
        var g_ptr = grad.unsafe_ptr()

        var zero = SIMD[DType.float32, 8](0.0)
        for j in range(0, simd_end, 8):
            g_ptr.store[8](j, zero)
        for j in range(simd_end, dim):
            grad[j] = 0.0

        var scale_base = Float32(2.0) / Float32(count)
        var sq_err_sum: Float32 = 0.0
        for i in range(start, start + count):
            var row_off = i * dim
            var pred_vec = SIMD[DType.float32, 8](0.0)
            for j in range(0, simd_end, 8):
                pred_vec += w_ptr.load[8](j) * f_ptr.load[8](row_off + j)
            var pred = pred_vec.reduce_add()
            for j in range(simd_end, dim):
                pred += self.weights[j] * features[row_off + j]

            var err = pred - labels[i]
            sq_err_sum += err * err
            var coeff = err * scale_base
            for j in range(0, simd_end, 8):
                g_ptr.store[8](j, g_ptr.load[8](j) + coeff * f_ptr.load[8](row_off + j))
            for j in range(simd_end, dim):
                grad[j] += coeff * features[row_off + j]

        var lr = self.learning_rate
        for j in range(0, simd_end, 8):
            w_ptr.store[8](j, w_ptr.load[8](j) - lr * g_ptr.load[8](j))
        for j in range(simd_end, dim):
            self.weights[j] -= lr * grad[j]
        return sq_err_sum

    fn train_local(mut self, features: List[Float32], labels: List[Float32], epochs: Int, batch_size: Int) raises -> Float32:
        """
        Local training on a linear model with squared loss: `epochs` passes over
        the local data in minibatches of `batch_size` (the last batch may be smaller).
        features is row-major with len(self.weights) values per example.
        Returns the mean squared error over the last epoch, measured before each update.
        """
        var dim = len(self.weights)
        var n = len(labels)
        if n == 0:
            raise Error("train_local: no examples")
        if len(features) != n * dim:
            raise Error("train_local: len(features) must equal len(labels) * len(weights)")
        if epochs < 1 or batch_size < 1:
            raise Error("train_local: epochs and batch_size must be at least 1")
        var grad = List[Float32](capacity=dim)
        grad.resize(dim, 0.0)
        var last_loss: Float32 = 0.0
        for _ in range(epochs):
            var total: Float32 = 0.0
            var start = 0
            while start < n:
                var count = batch_size
                if start + count > n:
                    count = n - start
                total += self._batch_step(features, labels, start, count, dim, grad)
                start += count
            last_loss = total / Float32(n)
        return last_loss

    fn build_update(
        self,
        client_id: String,
        original_weights: List[Float32],
        example_count: Int,
    ) raises -> ClientUpdate:
        """
        Builds the update to send back after local training. If training diverged
        (any delta value is NaN or Inf), returns an update with success = False
        and no delta, so the aggregator skips it instead of being corrupted.
        Raises on a length mismatch, like get_parameter_delta.
        """
        var delta = self.get_parameter_delta(original_weights)
        for i in range(len(delta)):
            if isnan(delta[i]) or isinf(delta[i]):
                return ClientUpdate(client_id, List[Float32](), example_count, False)
        return ClientUpdate(client_id, delta^, example_count, True)
