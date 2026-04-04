# rs-lattice-random-walks

A high-performance Monte Carlo simulator for random walks on 3D crystal lattices. Estimates the probability that a walker starting at the origin eventually returns to the origin.

## Supported Lattices

| Name | Flag | Neighbors | Step vectors |
|------|------|-----------|-------------|
| Simple Cubic | `sc` | 6 | ±x, ±y, ±z |
| Body-Centered Cubic | `bcc` | 8 | All (±1, ±1, ±1) |
| Face-Centered Cubic | `fcc` | 12 | All permutations of (±1, ±1, 0) |
| Diamond | `diamond` | 4 | Tetrahedral — alternating sublattices |

## Usage

```
rs-lattice-random-walks [LATTICE] [NUM_WALKS] [MAX_STEPS]
```

| Argument | Description | Default |
|----------|-------------|---------|
| `LATTICE` | `sc`, `bcc`, `fcc`, or `diamond` | `sc` |
| `NUM_WALKS` | Number of independent walks to simulate | `100000` |
| `MAX_STEPS` | Maximum steps per walk before declaring non-return | `1000000` |

## Building

Requires Rust 1.85+ (edition 2024).

```sh
# Debug build (slow — use release for benchmarking)
cargo build

# Optimized release build
cargo build --release
```

The `[profile.release]` section in `Cargo.toml` is already tuned for maximum throughput:

```toml
[profile.release]
opt-level = 3       # Maximum optimization
lto = true          # Link-Time Optimization
codegen-units = 1   # Single codegen unit for better inlining
panic = "abort"     # Remove stack-unwinding overhead
```

## Implementation

### Parallelism

Each walk is fully independent. Rayon's `into_par_iter()` distributes the walks across all available CPU cores with no synchronization required between threads. Each thread owns its own RNG instance, eliminating lock contention.

### RNG strategy

Each walk is seeded with a unique `u64` drawn from `ThreadRng` (a cryptographically seeded OS-backed RNG) before the parallel phase. The per-walk RNG is [Xoshiro256++](https://prng.di.unimi.it/), a fast, high-quality non-cryptographic PRNG.

### Batched bit extraction

`gen_range()` generates a full 64-bit word per call and discards most of it. This simulator instead extracts only as many bits as needed per step and reuses the remaining bits for subsequent steps — amortizing each RNG call across multiple steps:

| Lattice | Bits/step | Steps per u64 | Rejection rate |
|---------|-----------|---------------|----------------|
| Diamond | 2 | 32 | 0% |
| BCC | 3 | 21 | 0% |
| SC | 3 | ~16 | 25% (values 6–7 discarded) |
| FCC | 4 | ~12 | 25% (values 12–15 discarded) |

BCC and Diamond have power-of-two neighbor counts, so all drawn values map to valid directions with no waste.

### Even-step parity optimization

On SC, BCC, and Diamond lattices, the sum of coordinates changes parity each step (it is odd after an odd number of steps and even after an even number). Since the origin has coordinate sum 0 (even), the walker can only return at even step counts. The inner loop processes two steps per iteration and checks the origin condition only once, halving comparison overhead. FCC does not share this property and checks every step.

### Measured performance (10k walks × 1M steps, release)

| Lattice | Time | Relative |
|---------|------|----------|
| BCC | ~1.7s | 1.0× |
| Diamond | ~1.8s | ~1.0× |
| SC | ~5.5s | ~3.2× |
| FCC | ~6.7s | ~3.9× |

## Dependencies

| Crate | Purpose |
|-------|---------|
| `rayon` | Data-parallel iteration across CPU cores |
| `rand` | Thread-local OS-seeded RNG for seed generation |
| `rand_xoshiro` | Xoshiro256++ fast per-walk PRNG |
