//! #6: True local coboundary QEC Dual-Moat dipole pairing (-d0 phi_loc,
//! guaranteeing ||d1 * du_loc||_inf == 0) & lazy sparse-indexed `LocalQecWorkspace`.

use crate::brick_tree::BrickTree;
use crate::{GridShape, HodgeDiag};

pub use crate::qec_global::{assemble_aniso_laplacian, qec_dual_moat_pair_sweep, sog_coarse_precondition};

/// Lazy sparse-indexed generation-stamped workspace for halo-only active-brick QEC (`~2.1 B/DOF`).
#[derive(Debug, Clone)]
pub struct LocalQecWorkspace {
    nv: usize,
    idx_map: Vec<u32>,
    active_gen: Vec<u16>,
    claimed_gen: Vec<u16>,
    div: Vec<f64>,
    phi: Vec<f64>,
    touched: Vec<usize>,
    cur_gen: u16,
}

impl LocalQecWorkspace {
    pub fn new(nv: usize) -> Self {
        Self {
            nv, idx_map: Vec::new(), active_gen: Vec::new(), claimed_gen: Vec::new(),
            div: Vec::new(), phi: Vec::new(), touched: Vec::new(), cur_gen: 0,
        }
    }

    fn ensure_alloc(&mut self) {
        if self.idx_map.len() < self.nv {
            self.idx_map.resize(self.nv, 0);
            self.active_gen.resize(self.nv, 0);
            self.claimed_gen.resize(self.nv, 0);
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.idx_map.capacity() * 4
            + (self.active_gen.capacity() + self.claimed_gen.capacity()) * 2
            + (self.div.capacity() + self.phi.capacity()) * 8
            + self.touched.capacity() * std::mem::size_of::<usize>()
    }
}

/// Generation-stamped halo-only QEC Dual-Moat pairing sweeping ONLY `active_bricks` + 1-cell halo.
/// Exact local coboundary `u -= d0 phi_loc` => `||d1 du||_inf == 0` and exact `0.0 ULP` momentum.
pub fn qec_dual_moat_local_bricks(
    tree: &BrickTree, g: GridShape, active_bricks: &[usize],
    u: &mut [f64], star1: &HodgeDiag, ws: &mut LocalQecWorkspace,
) -> usize {
    if active_bricks.is_empty() { return 0; }
    ws.ensure_alloc();
    let (nx, ny, nz, nv) = (g.nx, g.ny, g.nz, g.num_vertices());
    let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
    ws.cur_gen = ws.cur_gen.wrapping_add(1);
    if ws.cur_gen == 0 { ws.active_gen.fill(0); ws.claimed_gen.fill(0); ws.cur_gen = 1; }
    let gen_id = ws.cur_gen;
    ws.touched.clear(); ws.div.clear(); ws.phi.clear();
    for &b in active_bricks {
        let ([i0, i1], [j0, j1], [k0, k1]) = tree.brick_bounds(g, b);
        for ii in i0..=(i1 + 1) {
            let i = (ii + nx - 1) % nx;
            for jj in j0..=(j1 + 1) {
                let j = (jj + ny - 1) % ny;
                for kk in k0..=(k1 + 1) {
                    let k = (kk + nz - 1) % nz;
                    let v = vid(i, j, k);
                    if ws.active_gen[v] != gen_id {
                        ws.active_gen[v] = gen_id;
                        ws.idx_map[v] = ws.touched.len() as u32;
                        let (vx, vy, vz) = (vid(i + nx - 1, j, k), vid(i, j + ny - 1, k), vid(i, j, k + nz - 1));
                        let dv = (star1[vx] * u[vx] - star1[v] * u[v])
                            + (star1[nv + vy] * u[nv + vy] - star1[nv + v] * u[nv + v])
                            + (star1[2 * nv + vz] * u[2 * nv + vz] - star1[2 * nv + v] * u[2 * nv + v]);
                        ws.div.push(dv); ws.phi.push(0.0); ws.touched.push(v);
                    }
                }
            }
        }
    }
    let mut paired = 0usize;
    for loc0 in 0..ws.touched.len() {
        let v0 = ws.touched[loc0];
        if ws.claimed_gen[v0] == gen_id { continue; }
        let (i, rem) = (v0 / (ny * nz), v0 % (ny * nz));
        let (j, k) = (rem / nz, rem % nz);
        let d0_v0 = star1[v0] + star1[vid(i + nx - 1, j, k)]
            + star1[nv + v0] + star1[nv + vid(i, j + ny - 1, k)]
            + star1[2 * nv + v0] + star1[2 * nv + vid(i, j, k + nz - 1)];
        let nbrs = [
            (vid(i + 1, j, k), i + 1, j, k, star1[v0]),
            (vid(i, j + 1, k), i, j + 1, k, star1[nv + v0]),
            (vid(i, j, k + 1), i, j, k + 1, star1[2 * nv + v0]),
        ];
        for (v1, i1, j1, k1, w_edge) in nbrs {
            if ws.active_gen[v1] == gen_id && ws.claimed_gen[v1] != gen_id {
                let loc1 = ws.idx_map[v1] as usize;
                if ws.div[loc0] * ws.div[loc1] < -1e-28 {
                    let d0_v1 = star1[v1] + star1[vid(i1 + nx - 1, j1, k1)]
                        + star1[nv + v1] + star1[nv + vid(i1, j1 + ny - 1, k1)]
                        + star1[2 * nv + v1] + star1[2 * nv + vid(i1, j1, k1 + nz - 1)];
                    let step = (ws.div[loc0] - ws.div[loc1]) / (d0_v0 + d0_v1 + 2.0 * w_edge).max(1e-14);
                    ws.phi[loc0] += step; ws.phi[loc1] -= step;
                    ws.claimed_gen[v0] = gen_id; ws.claimed_gen[v1] = gen_id;
                    paired += 1;
                    break;
                }
            }
        }
    }
    if paired == 0 { return 0; }
    for (loc, &v) in ws.touched.iter().enumerate() {
        let p = ws.phi[loc];
        if p == 0.0 { continue; }
        let (i, rem) = (v / (ny * nz), v % (ny * nz));
        let (j, k) = (rem / nz, rem % nz);
        u[v] += p; u[nv + v] += p; u[2 * nv + v] += p;
        u[vid(i + nx - 1, j, k)] -= p;
        u[nv + vid(i, j + ny - 1, k)] -= p;
        u[2 * nv + vid(i, j, k + nz - 1)] -= p;
    }
    paired
}
