use rayon::prelude::*;
use rand::{thread_rng, Rng};
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// The simulation function for a single walk
fn simulate_3d_walk(max_steps: usize, seed: u64) -> bool {
    // We instantiate a local, ultra-fast RNG for THIS specific thread.
    // Sharing a single RNG across threads requires locking, which destroys performance.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    
    let mut x = 0i32;
    let mut y = 0i32;
    let mut z = 0i32;

    for _ in 0..max_steps {
        // Generate a random number from 0 to 5
        let step = rng.gen_range(0..6); 
        
        match step {
            0 => x += 1,
            1 => x -= 1,
            2 => y += 1,
            3 => y -= 1,
            4 => z += 1,
            _ => z -= 1,
        }

        // Did we return to origin?
        if x == 0 && y == 0 && z == 0 {
            return true;
        }
    }
    false
}

fn main() {
    let num_walks = 100_000;
    let max_steps = 1_000_000; // Cap to prevent infinite loops (especially in 2D)

    println!("Simulating {} walks...", num_walks);

    // Generate unique seeds for each walk beforehand so our fast RNGs are truly random
    let seeds: Vec<u64> = (0..num_walks).map(|_| thread_rng().r#gen()).collect();

    // The Magic Line: `into_par_iter()` splits the workload across all CPU cores automatically!
    let returns_to_origin: usize = seeds.into_par_iter()
        .map(|seed| {
            if simulate_3d_walk(max_steps, seed) { 1 } else { 0 }
        })
        .sum(); // Automatically safely sums the results from all threads

    let probability = (returns_to_origin as f64) / (num_walks as f64);
    println!("Approximate return probability: {:.5}", probability);
}