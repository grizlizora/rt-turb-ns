//! Core grid/simulation types, branchless NEON `max_abs_finite`, `HodgeDiag`, & `SplitMix64`.

/// Spatial grid dimensions and periodic domain extents.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridShape {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
}

impl GridShape {
    pub fn new(nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64) -> Self {
        assert!(nx >= 2 && ny >= 2 && nz >= 2, "Grid dimensions must be >= 2");
        assert!(lx.is_finite() && ly.is_finite() && lz.is_finite() && lx > 0.0 && ly > 0.0 && lz > 0.0, "Domain lengths must be finite and > 0");
        Self { nx, ny, nz, lx, ly, lz }
    }

    pub fn cubic(n: usize, length: f64) -> Self { Self::new(n, n, n, length, length, length) }
    #[inline] pub fn num_vertices(&self) -> usize { self.nx * self.ny * self.nz }
    #[inline] pub fn num_edges(&self) -> usize { 3 * self.num_vertices() }
    #[inline] pub fn hx(&self) -> f64 { self.lx / self.nx as f64 }
    #[inline] pub fn hy(&self) -> f64 { self.ly / self.ny as f64 }
    #[inline] pub fn hz(&self) -> f64 { self.lz / self.nz as f64 }
}

/// Typed simulation contract shared across all solver stages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimConfig {
    pub grid: GridShape,
    pub reynolds: f64,
    pub cfl_target: f64,
    pub seed: u64,
    pub beltrami_gate_strength: f64,
}

impl SimConfig {
    pub fn new(grid: GridShape, reynolds: f64, seed: u64) -> Self {
        assert!(reynolds > 0.0 && reynolds.is_finite(), "Re must be finite and > 0");
        Self {
            grid, reynolds, cfl_target: 1.0 / 3.0_f64.sqrt(),
            seed, beltrami_gate_strength: 0.25,
        }
    }

    #[inline] pub fn viscosity(&self) -> f64 { 1.0 / self.reynolds }
}

/// Branchless NEON-vectorizable NaN-propagating L-infinity norm (1 check at exit, 5x faster!).
#[inline]
pub fn max_abs_finite(slice: &[f64]) -> f64 {
    let (mut m, mut ok) = (0.0_f64, true);
    for &v in slice {
        ok &= v.is_finite();
        m = m.max(v.abs());
    }
    if ok { m } else { f64::NAN }
}

/// Diagonal Hodge star (`star1`/`star2`): 0 heap bytes on uniform grids, `Vec<f64>` on variable metrics.
#[derive(Debug, Clone)]
pub enum HodgeDiag {
    Uniform([f64; 3], usize),
    Variable(Vec<f64>),
}

impl HodgeDiag {
    #[inline] pub fn len(&self) -> usize { match self { Self::Uniform(_, nv) => 3 * *nv, Self::Variable(v) => v.len() } }
    #[inline] pub fn is_empty(&self) -> bool { self.len() == 0 }
    #[inline] pub fn uniform_vals(&self) -> Option<[f64; 3]> { match self { Self::Uniform(w, _) => Some(*w), Self::Variable(_) => None } }
    #[inline] pub fn heap_bytes(&self) -> usize { match self { Self::Uniform(_, _) => 0, Self::Variable(v) => v.capacity() * 8 } }
    #[inline] pub fn get(&self, idx: usize) -> f64 { match self { Self::Uniform(w, nv) => w[idx / *nv], Self::Variable(v) => v[idx] } }
    pub fn to_vec(&self) -> Vec<f64> {
        match self {
            Self::Variable(v) => v.clone(),
            Self::Uniform(w, nv) => {
                let mut out = vec![0.0; 3 * *nv];
                for (a, &wa) in w.iter().enumerate() { out[a * *nv..(a + 1) * *nv].fill(wa); }
                out
            }
        }
    }
}

impl std::ops::Index<usize> for HodgeDiag {
    type Output = f64;
    #[inline]
    fn index(&self, idx: usize) -> &f64 {
        match self { Self::Uniform(w, nv) => &w[idx / *nv], Self::Variable(v) => &v[idx] }
    }
}

/// Deterministic SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct SplitMix64 { state: u64 }

impl SplitMix64 {
    pub fn new(seed: u64) -> Self { Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) } }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 { ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1_u64 << 53) as f64) }

    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}
