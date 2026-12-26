//! Conforming 2:1 non-conforming torus prolongation (P0, P1, P2)
//! satisfying d0_f * P0 = P1 * d0_c, d1_f * P1 = P2 * d1_c, B1_T * B2_T = 0,
//! K_curl_T^T = K_curl_T, and K_curl_T * d0_T = 0 across 2:1 hanging nodes.

use crate::dec_topology::PeriodicDecComplex;
use crate::sparse_mat::SparseMat;
use crate::GridShape;

/// Conforming coarse-to-fine (2:1) prolongation bundle for cochains C^0, C^1, C^2.
#[derive(Debug, Clone)]
pub struct Conforming2to1Prolongation {
    pub coarse: PeriodicDecComplex,
    pub fine: PeriodicDecComplex,
    pub p0: SparseMat,
    pub p1: SparseMat,
    pub p2: SparseMat,
}

impl Conforming2to1Prolongation {
    pub fn build(coarse_grid: GridShape) -> Self {
        let fine_grid = GridShape::new(
            2 * coarse_grid.nx, 2 * coarse_grid.ny, 2 * coarse_grid.nz,
            coarse_grid.lx, coarse_grid.ly, coarse_grid.lz,
        );
        let coarse = PeriodicDecComplex::build(coarse_grid);
        let fine = PeriodicDecComplex::build(fine_grid);
        let p0 = build_p0(&coarse, &fine);
        let p1 = build_p1(&coarse, &fine);
        let p2 = build_p2(&coarse, &fine);
        Self { coarse, fine, p0, p1, p2 }
    }

    pub fn pulled_back_k_curl(&self) -> SparseMat {
        self.p1.transpose().matmul(&self.fine.k_curl.matmul(&self.p1))
    }

    pub fn commutation_errors(&self) -> (f64, f64) {
        let err0 = self.fine.d0.matmul(&self.p0).diff_max_abs(&self.p1.matmul(&self.coarse.d0));
        let err1 = self.fine.d1.matmul(&self.p1).diff_max_abs(&self.p2.matmul(&self.coarse.d1));
        (err0, err1)
    }
}

fn build_p0(c: &PeriodicDecComplex, f: &PeriodicDecComplex) -> SparseMat {
    let mut p0 = SparseMat::zeros(f.grid.num_vertices(), c.grid.num_vertices());
    for i in 0..f.grid.nx {
        for j in 0..f.grid.ny {
            for k in 0..f.grid.nz {
                let fr = f.vid(i, j, k);
                let (ci, cj, ck) = (i / 2, j / 2, k / 2);
                let xs: &[usize] = if i % 2 == 0 { &[0] } else { &[0, 1] };
                let ys: &[usize] = if j % 2 == 0 { &[0] } else { &[0, 1] };
                let zs: &[usize] = if k % 2 == 0 { &[0] } else { &[0, 1] };
                let w = 1.0 / (xs.len() * ys.len() * zs.len()) as f64;
                for &dx in xs {
                    for &dy in ys {
                        for &dz in zs { p0.add_entry(fr, c.vid(ci + dx, cj + dy, ck + dz), w); }
                    }
                }
            }
        }
    }
    p0
}

fn build_p1(c: &PeriodicDecComplex, f: &PeriodicDecComplex) -> SparseMat {
    let mut p1 = SparseMat::zeros(f.grid.num_edges(), c.grid.num_edges());
    for axis in 0..3 {
        for i in 0..f.grid.nx {
            for j in 0..f.grid.ny {
                for k in 0..f.grid.nz {
                    let fr = f.eid(axis, i, j, k);
                    let (ci, cj, ck) = (i / 2, j / 2, k / 2);
                    let xs: &[usize] = if axis == 0 || i % 2 == 0 { &[0] } else { &[0, 1] };
                    let ys: &[usize] = if axis == 1 || j % 2 == 0 { &[0] } else { &[0, 1] };
                    let zs: &[usize] = if axis == 2 || k % 2 == 0 { &[0] } else { &[0, 1] };
                    let w = 0.5 / (xs.len() * ys.len() * zs.len()) as f64;
                    for &dx in xs {
                        for &dy in ys {
                            for &dz in zs { p1.add_entry(fr, c.eid(axis, ci + dx, cj + dy, ck + dz), w); }
                        }
                    }
                }
            }
        }
    }
    p1
}

fn build_p2(c: &PeriodicDecComplex, f: &PeriodicDecComplex) -> SparseMat {
    let mut p2 = SparseMat::zeros(f.grid.num_edges(), c.grid.num_edges());
    for axis in 0..3 {
        for i in 0..f.grid.nx {
            for j in 0..f.grid.ny {
                for k in 0..f.grid.nz {
                    let fr = f.eid(axis, i, j, k);
                    let (ci, cj, ck) = (i / 2, j / 2, k / 2);
                    let xs: &[usize] = if axis == 0 && i % 2 == 1 { &[0, 1] } else { &[0] };
                    let ys: &[usize] = if axis == 1 && j % 2 == 1 { &[0, 1] } else { &[0] };
                    let zs: &[usize] = if axis == 2 && k % 2 == 1 { &[0, 1] } else { &[0] };
                    let w = 0.25 / (xs.len() * ys.len() * zs.len()) as f64;
                    for &dx in xs {
                        for &dy in ys {
                            for &dz in zs { p2.add_entry(fr, c.eid(axis, ci + dx, cj + dy, ck + dz), w); }
                        }
                    }
                }
            }
        }
    }
    p2
}
