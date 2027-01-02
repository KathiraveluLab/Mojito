# Mojito

**Mojo-based Integrated Task Orchestrator**

> "Execution comes to you. Data does not leave you."

Mojito is a high-performance, privacy-preserving federated orchestration framework built with the **Mojo** programming language. It is designed to enable complex workflows, such as transfer learning across sensitive data silos (Healthcare, Finance, etc.), while maintaining strict GDPR compliance and "near-zero" data movement.

---

## Key Philosophy

Traditional distributed systems move massive datasets to centralized compute clusters. **Mojito** flips this paradigm:

1.  **Data Stays Home:** Raw data never leaves the local environment.
2.  **Lightweight Execution:** Tiny, Mojo-native binaries (<50MB) are pushed to the data.
3.  **Privacy-First:** Only anonymized parameter deltas (gradients) are returned for aggregation.
4.  **Hardware-Native:** Leverages Mojo's SIMD and ownership model for C-level performance on local hardware.

---

## Installation

Mojo is required to run the local training loops. The recommended way to install Mojo on Linux is via **pixi**:

1.  **Install Pixi**:
    ```bash
    curl -fsSL https://pixi.sh/install.sh | sh
    ```
2.  **Add Mojo to your project**:
    ```bash
    pixi add mojo
    ```
3.  **Enter the environment**:
    ```bash
    pixi shell
    ```

For detailed installation options and OS-specific instructions, refer to the [official Modular documentation](https://docs.modular.com/).

On macOS with Apple Silicon, the same steps work: `pixi.toml` also lists the `osx-arm64` platform. This was tested with Mojo 0.26.2.

---

## Project Structure

```text
Mojito/
├── pixi.toml
├── src/
│   └── mojito/
│       ├── __init__.mojo          # Package exports
│       ├── aggregator.mojo        # ClientUpdate, Aggregator, FedAvg
│       ├── health.mojo            # ClientHealth: Manage stage feedback into Find
│       ├── local_training.mojo    # FederatedClient local training logic
│       └── registry.mojo          # ClientRegistry: Find stage client selection
├── examples/
│   └── local_training_spike.mojo  # Runnable local training simulation
└── tests/
    ├── test_aggregator.mojo
    ├── test_health.mojo
    ├── test_local_training.mojo
    ├── test_registry.mojo
    └── test_train_local.mojo
```

---

## Technical Spike: Local Training Loop

The project recently reached a milestone with the implementation of a pure Mojo local training loop:

- **Library:** `src/mojito/local_training.mojo`
- **Spike Entrypoint:** `examples/local_training_spike.mojo`
- **Features:** 
    - **SIMD-Optimized:** Direct hardware mapping for weight updates.
    - **No Python Overhead:** 100% Mojo-native code for minimal container footprints.
    - **Privacy Step (prototype):** `src/mojito/privacy.mojo` clips each update to a norm bound and adds Gaussian noise. There is no formal differential privacy guarantee yet: no privacy accounting, and the random generator is not cryptographically secure.

### Running the Spike

If you have Pixi and Mojo installed, you can run the local training simulation with:

```bash
pixi run spike
```

Or directly with Mojo:

```bash
mojo run -I src examples/local_training_spike.mojo
```

To build a standalone binary for containerized deployment:

```bash
pixi run build
# or: mojo build -I src examples/local_training_spike.mojo -o build/mojito_spike
```

### Running Tests

Run the full test suite via Pixi:

```bash
pixi run test
```

Or run individual test modules directly with Mojo:

```bash
mojo run -I src tests/test_aggregator.mojo
mojo run -I src tests/test_local_training.mojo
mojo run -I src tests/test_train_local.mojo
```

---

## Compliance

- **GDPR:** Built with data minimization and purpose limitation at the core.
- **Health Insurance Portability and Accountability Act (HIPAA):** Ensures patient privacy.
- **Payment Card Industry Data Security Standard (PCI DSS):** Designed to eliminate the primary audit liability of data transit.

---

