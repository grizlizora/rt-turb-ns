//! #8: 2:1 graded anisotropic dyadic brick tree T_brick with adaptive brick sizing
//! (`s=8` for N>=64, `s=4` for 16<=N<=32), exact 3D brick bounds, Gaussian vector-norm vorticity
//! flatness threshold `5/3`, per-brick `t_levels`, and helix-mhd refractory cooldown (`R_ref=3`).

use crate::GridShape;

/// Adaptive brick edge size keeping `(s+2)^3` brick+halo inside L1D cache.
#[inline]
pub fn brick_size_for_grid(g: GridShape) -> usize {
    let m = g.nx.min(g.ny).min(g.nz);
    if m >= 64 { 8 } else if m >= 16 { 4 } else { (m / 2).max(2) }
}

/// Exact inverse of `brick_bounds` (`[(c*n)/nb, ((c+1)*n)/nb)`) even when `n % nb != 0`.
#[inline]
pub fn brick_index_of(coord: usize, n: usize, nb: usize) -> usize {
    (((coord + 1) * nb - 1) / n).min(nb - 1)
}

/// 2:1 graded anisotropic brick tree over a periodic 3D coarse lattice.
#[derive(Debug, Clone)]
pub struct BrickTree {
    pub dims: [usize; 3],
    pub levels: Vec<[u8; 3]>,
    pub t_levels: Vec<u8>,
    pub refractory: Vec<u8>,
}

impl BrickTree {
    pub fn new(nx: usize, ny: usize, nz: usize, init_levels: Vec<[u8; 3]>) -> Self {
        let n = nx * ny * nz;
        assert_eq!(init_levels.len(), n);
        Self { dims: [nx, ny, nz], levels: init_levels, t_levels: vec![0; n], refractory: vec![0; n] }
    }

    pub fn num_bricks(&self) -> usize { self.levels.len() }

    pub fn heap_bytes(&self) -> usize {
        self.levels.capacity() * 3 + self.t_levels.capacity() + self.refractory.capacity()
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i % self.dims[0]) * self.dims[1] * self.dims[2]
            + (j % self.dims[1]) * self.dims[2]
            + (k % self.dims[2])
    }

    /// Exact 3D vertex index bounds `([i0, i1], [j0, j1], [k0, k1])` for brick `b`.
    #[inline]
    pub fn brick_bounds(&self, g: GridShape, b: usize) -> ([usize; 2], [usize; 2], [usize; 2]) {
        let [bx, by, bz] = self.dims;
        let (bi, bj, bk) = (b / (by * bz), (b / bz) % by, b % bz);
        let span = |c: usize, nb: usize, n: usize| [(c * n) / nb, ((c + 1) * n) / nb];
        (span(bi, bx, g.nx), span(bj, by, g.ny), span(bk, bz, g.nz))
    }

    /// Update per-brick temporal LTS levels using exact 3D Gaussian vector-norm vorticity flatness
    /// threshold `5/3`, refractory cooldown (`R_ref=3`), dynamic cap `l_max`, and 2:1 grading.
    pub fn schedule_brick_levels(
        &mut self,
        stiffness: &[f64],
        flatness: &[f64],
        has_obstacle: &[bool],
        dt: f64,
        l_max: u8,
    ) {
        let sigma_stab = 1.0 / 3.0_f64.sqrt();
        let mut sorted_s = stiffness.to_vec();
        sorted_s.sort_by(|a, b| a.total_cmp(b));
        let med_s = sorted_s[sorted_s.len() / 2];
        let flat_thresh = 5.0 / 3.0;
        for b in 0..self.t_levels.len() {
            let active = has_obstacle[b] || (flatness[b] > flat_thresh && stiffness[b] > med_s);
            let want = if active {
                ((stiffness[b] * dt / sigma_stab).max(1.0).log2().ceil() as u8).min(l_max)
            } else {
                0
            };
            if want > self.t_levels[b] {
                self.t_levels[b] = want;
                self.refractory[b] = 3;
            } else if self.refractory[b] > 0 {
                self.refractory[b] -= 1;
            } else {
                self.t_levels[b] = want;
            }
        }
        self.enforce_2_to_1_grading();
    }

    /// Enforce strict 2:1 grading: |l_a(p) - l_a(q)| <= 1 and |t(p) - t(q)| <= 1 across neighbors.
    pub fn enforce_2_to_1_grading(&mut self) -> usize {
        let [nx, ny, nz] = self.dims;
        let mut sweeps = 0usize;
        loop {
            let mut changed = false;
            for i in 0..nx { for j in 0..ny { for k in 0..nz {
                let c = self.idx(i, j, k);
                let nbrs = [
                    self.idx((i + 1) % nx, j, k), self.idx((i + nx - 1) % nx, j, k),
                    self.idx(i, (j + 1) % ny, k), self.idx(i, (j + ny - 1) % ny, k),
                    self.idx(i, j, (k + 1) % nz), self.idx(i, j, (k + nz - 1) % nz),
                ];
                for nb in nbrs {
                    for a in 0..3 {
                        if self.levels[nb][a] > self.levels[c][a] + 1 {
                            self.levels[c][a] = self.levels[nb][a] - 1;
                            changed = true;
                        }
                    }
                    if self.t_levels[nb] > self.t_levels[c] + 1 {
                        self.t_levels[c] = self.t_levels[nb] - 1;
                        changed = true;
                    }
                }
            } } }
            sweeps += 1;
            if !changed { break; }
        }
        sweeps
    }

    pub fn is_2_to_1_graded(&self) -> bool {
        let [nx, ny, nz] = self.dims;
        for i in 0..nx { for j in 0..ny { for k in 0..nz {
            let c_idx = self.idx(i, j, k);
            let (c, ct) = (self.levels[c_idx], self.t_levels[c_idx]);
            for nb_idx in [self.idx((i + 1) % nx, j, k), self.idx(i, (j + 1) % ny, k), self.idx(i, j, (k + 1) % nz)] {
                for (a, &ca) in c.iter().enumerate() { if ca.abs_diff(self.levels[nb_idx][a]) > 1 { return false; } }
                if ct.abs_diff(self.t_levels[nb_idx]) > 1 { return false; }
            }
        } } }
        true
    }
}
