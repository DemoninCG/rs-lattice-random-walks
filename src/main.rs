use rayon::prelude::*;
use rand::thread_rng;
use rand_xoshiro::rand_core::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::env;
use std::time::Instant;

#[derive(Clone, Copy)]
enum Lattice {
    SimpleCubic,
    BodyCenteredCubic,
    FaceCenteredCubic,
    Diamond,
}

impl Lattice {
    fn from_arg(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "sc" | "simple-cubic" => Some(Self::SimpleCubic),
            "bcc" | "body-centered-cubic" => Some(Self::BodyCenteredCubic),
            "fcc" | "face-centered-cubic" => Some(Self::FaceCenteredCubic),
            "diamond" => Some(Self::Diamond),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::SimpleCubic => "Simple Cubic (SC)",
            Self::BodyCenteredCubic => "Body-Centered Cubic (BCC)",
            Self::FaceCenteredCubic => "Face-Centered Cubic (FCC)",
            Self::Diamond => "Diamond",
        }
    }

    fn num_neighbors(self) -> usize {
        match self {
            Self::SimpleCubic => 6,
            Self::BodyCenteredCubic => 8,
            Self::FaceCenteredCubic => 12,
            Self::Diamond => 4,
        }
    }
}

// Simple cubic: 6 nearest neighbors along ±x, ±y, ±z
const SC_DIRS: [(i32, i32, i32); 6] = [
    ( 1, 0, 0), (-1, 0, 0),
    (0,  1, 0), (0, -1, 0),
    (0, 0,  1), (0, 0, -1),
];

// BCC: 8 nearest neighbors at the 8 body-diagonal directions (±1,±1,±1)
const BCC_DIRS: [(i32, i32, i32); 8] = [
    ( 1,  1,  1), ( 1,  1, -1), ( 1, -1,  1), ( 1, -1, -1),
    (-1,  1,  1), (-1,  1, -1), (-1, -1,  1), (-1, -1, -1),
];

// FCC: 12 nearest neighbors — all permutations of (±1,±1,0)
const FCC_DIRS: [(i32, i32, i32); 12] = [
    ( 1,  1, 0), ( 1, -1, 0), (-1,  1, 0), (-1, -1, 0),
    ( 1, 0,  1), ( 1, 0, -1), (-1, 0,  1), (-1, 0, -1),
    (0,  1,  1), (0,  1, -1), (0, -1,  1), (0, -1, -1),
];

// Diamond: two interpenetrating FCC sublattices with tetrahedral coordination.
// Each atom has 4 nearest neighbors, all on the opposite sublattice.
// Sublattice A neighbors (origin → body offsets):
const DIAMOND_A: [(i32, i32, i32); 4] = [
    ( 1,  1,  1), ( 1, -1, -1), (-1,  1, -1), (-1, -1,  1),
];
// Sublattice B neighbors (negated — body offsets → origin):
const DIAMOND_B: [(i32, i32, i32); 4] = [
    (-1, -1, -1), (-1,  1,  1), ( 1, -1,  1), ( 1,  1, -1),
];

/// Batched random bit extractor.
/// Instead of calling the RNG once per step (expensive), we call it once per u64
/// and extract many small random indices from the bits. This amortizes the RNG
/// call across 12–32 steps depending on the lattice type.
struct RngBits {
    buf: u64,
    remaining: u32,
}

impl RngBits {
    fn new() -> Self {
        Self { buf: 0, remaining: 0 }
    }

    /// Extract `n` raw bits as a u32.
    #[inline(always)]
    fn raw_bits(&mut self, n: u32, rng: &mut Xoshiro256PlusPlus) -> u32 {
        if self.remaining < n {
            self.buf = rng.next_u64();
            self.remaining = 64;
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.remaining -= n;
        val
    }

    /// Random index in `[0, bound)` via rejection sampling on `bits_per` raw bits.
    /// For power-of-2 bounds there are zero rejections.
    #[inline(always)]
    fn bounded(&mut self, bound: u32, bits_per: u32, rng: &mut Xoshiro256PlusPlus) -> u32 {
        loop {
            let v = self.raw_bits(bits_per, rng);
            if v < bound {
                return v;
            }
        }
    }
}

fn simulate_walk(lattice: Lattice, max_steps: usize, seed: u64) -> bool {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut bits = RngBits::new();
    let mut x: i32 = 0;
    let mut y: i32 = 0;
    let mut z: i32 = 0;

    match lattice {
        // SC/BCC/Diamond all have even-step parity: the walker can only revisit
        // the origin at even step counts. We unroll 2 steps per iteration and
        // check the origin condition only once, halving comparison overhead.
        Lattice::SimpleCubic => {
            // 6 directions → 3 bits with rejection (reject 6,7) ≈ 16 steps per u64
            let half = max_steps / 2;
            for _ in 0..half {
                let d = SC_DIRS[bits.bounded(6, 3, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                let d = SC_DIRS[bits.bounded(6, 3, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                if x == 0 && y == 0 && z == 0 { return true; }
            }
        }
        Lattice::BodyCenteredCubic => {
            // 8 = 2^3 directions → exactly 3 bits, zero rejections ≈ 21 steps per u64
            let half = max_steps / 2;
            for _ in 0..half {
                let d = BCC_DIRS[bits.raw_bits(3, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                let d = BCC_DIRS[bits.raw_bits(3, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                if x == 0 && y == 0 && z == 0 { return true; }
            }
        }
        Lattice::FaceCenteredCubic => {
            // 12 directions → 4 bits with rejection (reject 12–15) ≈ 12 steps per u64
            // FCC does NOT have even-step parity — origin is reachable at odd steps
            // (e.g. (1,1,0)→(0,1,1)→(0,0,0) in 3 steps), so we check every step.
            for _ in 0..max_steps {
                let d = FCC_DIRS[bits.bounded(12, 4, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                if x == 0 && y == 0 && z == 0 { return true; }
            }
        }
        Lattice::Diamond => {
            // 4 = 2^2 directions → exactly 2 bits, zero rejections ≈ 32 steps per u64
            // Walker alternates sublattices A→B→A→…; origin is on A, so only
            // reachable at even steps. Direction table depends on current sublattice.
            let half = max_steps / 2;
            for _ in 0..half {
                let d = DIAMOND_A[bits.raw_bits(2, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                let d = DIAMOND_B[bits.raw_bits(2, &mut rng) as usize];
                x += d.0; y += d.1; z += d.2;
                if x == 0 && y == 0 && z == 0 { return true; }
            }
        }
    }
    false
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: {} [LATTICE] [NUM_WALKS] [MAX_STEPS]", args[0]);
        println!();
        println!("Lattice types:");
        println!("  sc    Simple Cubic        (6 neighbors)  [default]");
        println!("  bcc   Body-Centered Cubic (8 neighbors)");
        println!("  fcc   Face-Centered Cubic (12 neighbors)");
        println!("  diamond                   (4 neighbors)");
        println!();
        println!("Examples:");
        println!("  {} sc 100000 1000000", args[0]);
        println!("  {} diamond 50_000 500_000", args[0]);
        return;
    }

    let lattice = if args.len() > 1 {
        Lattice::from_arg(&args[1]).unwrap_or_else(|| {
            eprintln!("Unknown lattice '{}'. Use --help for options.", args[1]);
            std::process::exit(1);
        })
    } else {
        Lattice::SimpleCubic
    };

    let num_walks: usize = args.get(2)
        .and_then(|s| s.replace('_', "").parse().ok())
        .unwrap_or(100_000);

    let max_steps: usize = args.get(3)
        .and_then(|s| s.replace('_', "").parse().ok())
        .unwrap_or(1_000_000);

    println!("Lattice:    {}", lattice.name());
    println!("Neighbors:  {}", lattice.num_neighbors());
    println!("Walks:      {}", num_walks);
    println!("Max steps:  {}", max_steps);
    println!();

    let seeds: Vec<u64> = {
        let mut rng = thread_rng();
        (0..num_walks).map(|_| rng.next_u64()).collect()
    };

    let start = Instant::now();

    let returns: usize = seeds.into_par_iter()
        .map(|seed| if simulate_walk(lattice, max_steps, seed) { 1 } else { 0 })
        .sum();

    let elapsed = start.elapsed();
    let probability = (returns as f64) / (num_walks as f64);

    println!("Returned:   {} / {}", returns, num_walks);
    println!("Probability: {:.6}", probability);
    println!("Elapsed:    {:.2?}", elapsed);
}