//! + #8: 6-bit (64-cell) QTT super-leaves and dyadic anisotropy factorization.

/// Fixed 6-bit (2^sx * 2^sy * 2^sz = 64) super-leaf layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuperLeafShape {
    pub sx: u8,
    pub sy: u8,
    pub sz: u8,
}

impl SuperLeafShape {
    pub fn new(sx: u8, sy: u8, sz: u8) -> Self {
        assert_eq!(sx + sy + sz, 6, "Super-leaf must satisfy sx+sy+sz=6 (64 cells)");
        Self { sx, sy, sz }
    }

    #[inline]
    pub fn dims(&self) -> (usize, usize, usize) {
        (1 << self.sx, 1 << self.sy, 1 << self.sz)
    }

    /// Exact O(1) QTT bit-interleaved index in 0..64 from local cell (ix, iy, iz).
    pub fn qtt_encode(&self, ix: usize, iy: usize, iz: usize) -> usize {
        let (nx, ny, nz) = self.dims();
        assert!(ix < nx && iy < ny && iz < nz, "Local super-leaf index out of bounds");
        let (mut idx, mut bit_pos) = (0usize, 0usize);
        let max_s = self.sx.max(self.sy).max(self.sz);
        for level in 0..max_s {
            if level < self.sx { idx |= ((ix >> level) & 1) << bit_pos; bit_pos += 1; }
            if level < self.sy { idx |= ((iy >> level) & 1) << bit_pos; bit_pos += 1; }
            if level < self.sz { idx |= ((iz >> level) & 1) << bit_pos; bit_pos += 1; }
        }
        idx
    }

    /// Exact O(1) inverse of `qtt_encode`: 0..64 -> (ix, iy, iz).
    pub fn qtt_decode(&self, idx: usize) -> (usize, usize, usize) {
        assert!(idx < 64, "QTT super-leaf index must be < 64");
        let (mut ix, mut iy, mut iz, mut bit_pos) = (0usize, 0usize, 0usize, 0usize);
        let max_s = self.sx.max(self.sy).max(self.sz);
        for level in 0..max_s {
            if level < self.sx { ix |= ((idx >> bit_pos) & 1) << level; bit_pos += 1; }
            if level < self.sy { iy |= ((idx >> bit_pos) & 1) << level; bit_pos += 1; }
            if level < self.sz { iz |= ((idx >> bit_pos) & 1) << level; bit_pos += 1; }
        }
        (ix, iy, iz)
    }
}

/// Anisotropy factorization: aspect ratio -> dyadic 2^{l_a} + residual stretch r_a in [1, 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisotropySplit {
    pub dyadic_levels: [u8; 3],
    pub residual_stretch: [f64; 3],
    pub leaf_shape: SuperLeafShape,
}

/// Allocate more super-leaf bits to LONGER physical axes so cell aspect ratio decreases.
pub fn factor_anisotropy(aspect: [f64; 3]) -> AnisotropySplit {
    let min_a = aspect[0].min(aspect[1]).min(aspect[2]).max(1e-12);
    let mut levels = [0u8; 3];
    let mut residual = [1.0; 3];
    let mut ratios = [1.0; 3];
    for a in 0..3 {
        let ratio = (aspect[a] / min_a).max(1.0);
        let l = ratio.log2().floor().clamp(0.0, 10.0) as u8;
        levels[a] = l;
        residual[a] = ratio / (1u64 << l) as f64;
        ratios[a] = ratio;
    }
    let mut bits = [1u8; 3];
    for _ in 0..3 {
        let mut best = 0usize;
        let mut best_cell_len = -1.0;
        for a in 0..3 {
            let cell_len = ratios[a] / (1u32 << bits[a]) as f64;
            if cell_len > best_cell_len && bits[a] < 4 {
                best_cell_len = cell_len;
                best = a;
            }
        }
        bits[best] += 1;
    }
    AnisotropySplit {
        dyadic_levels: levels,
        residual_stretch: residual,
        leaf_shape: SuperLeafShape::new(bits[0], bits[1], bits[2]),
    }
}
