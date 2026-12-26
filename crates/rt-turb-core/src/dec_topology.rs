//! #11: Integer 3D DEC topology (B1*B2 = 0, B2*B3 = 0),
//! metric-independent brick pairing P12 = +-1/8, and symmetric K_curl = P12 * d1.

use crate::sparse_mat::SparseMat;
use crate::GridShape;

/// Exact 12x6 metric-independent pairing P12 on reference brick [0,1]^3: (1/8) I_3 x 1_{4x2}.
pub fn unit_brick_p12() -> [[f64; 6]; 12] {
    let mut p = [[0.0; 6]; 12];
    for axis in 0..3 {
        for e in 0..4 {
            for f in 0..2 { p[axis * 4 + e][axis * 2 + f] = 0.125; }
        }
    }
    p
}

/// Periodic 3D DEC complex with exact integer coboundaries d0, d1, d2 and pairing P12.
#[derive(Debug, Clone)]
pub struct PeriodicDecComplex {
    pub grid: GridShape,
    pub d0: SparseMat,
    pub d1: SparseMat,
    pub d2: SparseMat,
    pub p12: SparseMat,
    pub k_curl: SparseMat,
}

impl PeriodicDecComplex {
    #[inline]
    pub fn vid(&self, i: usize, j: usize, k: usize) -> usize {
        ((i % self.grid.nx) * self.grid.ny + (j % self.grid.ny)) * self.grid.nz + (k % self.grid.nz)
    }

    #[inline]
    pub fn eid(&self, axis: usize, i: usize, j: usize, k: usize) -> usize {
        axis * self.grid.num_vertices() + self.vid(i, j, k)
    }

    /// Zero-storage lightweight complex for matrix-free & Spectral-DEC pipelines (`O(1)` init!).
    pub fn build_lightweight(grid: GridShape) -> Self {
        let empty = SparseMat::zeros(0, 0);
        Self { grid, d0: empty.clone(), d1: empty.clone(), d2: empty.clone(), p12: empty.clone(), k_curl: empty }
    }

    pub fn build(grid: GridShape) -> Self {
        let nv = grid.num_vertices();
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
        let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
        let eid = |a: usize, i: usize, j: usize, k: usize| a * nv + vid(i, j, k);

        let mut d0 = SparseMat::zeros(3 * nv, nv);
        let mut d1 = SparseMat::zeros(3 * nv, 3 * nv);
        let mut d2 = SparseMat::zeros(nv, 3 * nv);
        let mut p12 = SparseMat::zeros(3 * nv, 3 * nv);

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let v0 = vid(i, j, k);
                    d0.add_entry(eid(0, i, j, k), vid(i + 1, j, k), 1.0);
                    d0.add_entry(eid(0, i, j, k), v0, -1.0);
                    d0.add_entry(eid(1, i, j, k), vid(i, j + 1, k), 1.0);
                    d0.add_entry(eid(1, i, j, k), v0, -1.0);
                    d0.add_entry(eid(2, i, j, k), vid(i, j, k + 1), 1.0);
                    d0.add_entry(eid(2, i, j, k), v0, -1.0);

                    let fx = eid(0, i, j, k);
                    d1.add_entry(fx, eid(1, i, j, k), 1.0);
                    d1.add_entry(fx, eid(2, i, j + 1, k), 1.0);
                    d1.add_entry(fx, eid(1, i, j, k + 1), -1.0);
                    d1.add_entry(fx, eid(2, i, j, k), -1.0);

                    let fy = eid(1, i, j, k);
                    d1.add_entry(fy, eid(2, i, j, k), 1.0);
                    d1.add_entry(fy, eid(0, i, j, k + 1), 1.0);
                    d1.add_entry(fy, eid(2, i + 1, j, k), -1.0);
                    d1.add_entry(fy, eid(0, i, j, k), -1.0);

                    let fz = eid(2, i, j, k);
                    d1.add_entry(fz, eid(0, i, j, k), 1.0);
                    d1.add_entry(fz, eid(1, i + 1, j, k), 1.0);
                    d1.add_entry(fz, eid(0, i, j + 1, k), -1.0);
                    d1.add_entry(fz, eid(1, i, j, k), -1.0);

                    d2.add_entry(v0, eid(0, i + 1, j, k), 1.0);
                    d2.add_entry(v0, fx, -1.0);
                    d2.add_entry(v0, eid(1, i, j + 1, k), 1.0);
                    d2.add_entry(v0, fy, -1.0);
                    d2.add_entry(v0, eid(2, i, j, k + 1), 1.0);
                    d2.add_entry(v0, fz, -1.0);

                    for d1i in 0..2 {
                        for d2i in 0..2 {
                            for df in 0..2 {
                                p12.add_entry(eid(0, i, j + d1i, k + d2i), eid(0, i + df, j, k), 0.125);
                                p12.add_entry(eid(1, i + d1i, j, k + d2i), eid(1, i, j + df, k), 0.125);
                                p12.add_entry(eid(2, i + d1i, j + d2i, k), eid(2, i, j, k + df), 0.125);
                            }
                        }
                    }
                }
            }
        }
        let k_curl = p12.matmul(&d1);
        Self { grid, d0, d1, d2, p12, k_curl }
    }
}
