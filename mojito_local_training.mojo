from std.collections import List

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

fn main():
    print("--- Mojito Local Training Spike ---")

    var size = 1024
    # Initialize client with 1D weight array of size 1024
    var client = FederatedClient(size, 0.01)

    # Placeholder for local data (Execution comes to this data)
    var local_features = List[Float32](capacity=size)
    for _ in range(size):
        local_features.append(0.0)

    var local_labels = List[Float32](capacity=1)
    local_labels.append(0.0)

    # Run a few local rounds
    for round in range(5):
        print("Round", round)
        client.local_train_step(local_features, local_labels)

    print("Local training complete. Ready for gradient collection.")