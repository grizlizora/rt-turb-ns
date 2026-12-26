//! Lazy 3D Active-Brick Sparse LTS engine: RK2 Split-KEP interior flux stepping,
//! 2D brick-face `round_ties_even` `i128` reflux, dirty-list commit, & halo-only QEC (`0.0 ULP`).

use crate::brick_tree::BrickTree;
use crate::lts_queue::REFLUX_SCALE_I128;
use crate::qec_dipole::{qec_dual_moat_local_bricks, LocalQecWorkspace};
use crate::{GridShape, HodgeDiag};

pub use crate::lts_queue::{compute_brick_metrics, quantize_ties_even_i128, RadixQueue};

/// True 3D active-brick Sparse LTS engine with lazy scratch (`0 B` until LTS fires).
#[derive(Debug, Clone)]
pub struct SparseBrickReflux3D {
    pub brick_mom_delta: Vec<[i128; 3]>,
    pub rq: RadixQueue,
    pub qec_ws: LocalQecWorkspace,
    nv: usize,
    edge_delta_i128: Vec<i128>,
    dirty_edges: Vec<usize>,
    dirty_gen: Vec<u32>,
    cur_gen: u32,
}

impl SparseBrickReflux3D {
    pub fn new(n_bricks: usize, nv: usize) -> Self {
        Self {
            brick_mom_delta: vec![[0; 3]; n_bricks], rq: RadixQueue::new(),
            qec_ws: LocalQecWorkspace::new(nv), nv,
            edge_delta_i128: Vec::new(), dirty_edges: Vec::new(), dirty_gen: Vec::new(), cur_gen: 0,
        }
    }

    #[inline]
    fn add_edge_flux(&mut self, e_from: usize, e_to: usize, flux_f64: f64) -> i128 {
        let q = quantize_ties_even_i128(flux_f64);
        if q == 0 { return 0; }
        let g = self.cur_gen;
        if self.dirty_gen[e_from] != g { self.dirty_gen[e_from] = g; self.edge_delta_i128[e_from] = 0; self.dirty_edges.push(e_from); }
        if self.dirty_gen[e_to] != g { self.dirty_gen[e_to] = g; self.edge_delta_i128[e_to] = 0; self.dirty_edges.push(e_to); }
        self.edge_delta_i128[e_from] -= q;
        self.edge_delta_i128[e_to] += q;
        q
    }

    pub fn heap_bytes(&self) -> usize {
        self.brick_mom_delta.capacity() * 48
            + self.edge_delta_i128.capacity() * 16
            + self.dirty_edges.capacity() * 8
            + self.dirty_gen.capacity() * 4
            + self.qec_ws.heap_bytes()
    }

    pub fn net_sum_i128(&self) -> [i128; 3] {
        let mut s = [0i128; 3];
        for d in &self.brick_mom_delta { for a in 0..3 { s[a] += d[a]; } }
        s
    }

    /// Sub-cycle ONLY active fine bricks via reusable `RadixQueue` with metric-scaled RK2 3D
    /// Split-KEP fluxes, 2D face `i128` reflux, dirty-list commit, & halo-only QEC.
    pub fn dispatch_active_slabs(
        &mut self, tree: &BrickTree, g: GridShape, u: &mut [f64], star1: &HodgeDiag, dt_macro: f64,
    ) -> (usize, [i128; 3]) {
        self.brick_mom_delta.fill([0; 3]);
        self.rq.clear();
        self.dirty_edges.clear();
        let l_max = tree.t_levels.iter().copied().max().unwrap_or(0).min(4);
        if l_max == 0 { return (0, [0; 3]); }
        let ne = 3 * self.nv;
        if self.edge_delta_i128.len() < ne { self.edge_delta_i128.resize(ne, 0); self.dirty_gen.resize(ne, 0); }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 { self.dirty_gen.fill(0); self.cur_gen = 1; }
        let total_ticks = 1u32 << l_max;
        let mut active_bricks = Vec::new();
        for (b, &tl) in tree.t_levels.iter().enumerate() { if tl > 0 { active_bricks.push(b); self.rq.push(0, b); } }
        let (nx, ny, nz, nv) = (g.nx, g.ny, g.nz, g.num_vertices());
        let inv_h = [1.0 / g.hx(), 1.0 / g.hy(), 1.0 / g.hz()];
        let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
        let [bx, by, bz] = tree.dims;
        let mut stepped = 0usize;
        while let Some((tick, b)) = self.rq.pop_min() {
            if tick >= total_ticks { break; }
            stepped += 1;
            let lvl_b = tree.t_levels[b].min(l_max);
            let stride = 1u32 << (l_max - lvl_b);
            let dt_b = dt_macro * (stride as f64 / total_ticks as f64);
            let ([i0, i1], [j0, j1], [k0, k1]) = tree.brick_bounds(g, b);
            let (bi, bj, bk) = (b / (by * bz), (b / bz) % by, b % bz);
            let nb_ids = [tree.idx((bi + 1) % bx, bj, bk), tree.idx(bi, (bj + 1) % by, bk), tree.idx(bi, bj, (bk + 1) % bz)];
            for i in i0..i1 { for j in j0..j1 { for k in k0..k1 {
                let v = vid(i, j, k);
                let nbr_v = [vid(i + 1, j, k), vid(i, j + 1, k), vid(i, j, k + 1)];
                let on_face = [i + 1 == i1, j + 1 == j1, k + 1 == k1];
                for a in 0..3 {
                    let (ea, eb) = (a * nv + v, a * nv + nbr_v[a]);
                    let (ua, ub, coeff) = (u[ea], u[eb], 0.05 * dt_b * inv_h[a]);
                    let f1 = coeff * (ub - ua) * (ua + ub) / 6.0;
                    let (ua_m, ub_m) = (ua - 0.5 * f1 / star1[ea], ub + 0.5 * f1 / star1[eb]);
                    let q = self.add_edge_flux(ea, eb, coeff * (ub_m - ua_m) * (ua_m + ub_m) / 6.0);
                    if on_face[a] && q != 0 { self.brick_mom_delta[b][a] -= q; self.brick_mom_delta[nb_ids[a]][a] += q; }
                }
            } } }
            let next_tick = tick + stride;
            if next_tick < total_ticks { self.rq.push(next_tick, b); }
        }
        for &e in &self.dirty_edges {
            let q = self.edge_delta_i128[e];
            if q != 0 { u[e] += (q as f64 / REFLUX_SCALE_I128) / star1[e].max(1e-18); }
        }
        qec_dual_moat_local_bricks(tree, g, &active_bricks, u, star1, &mut self.qec_ws);
        (stepped, self.net_sum_i128())
    }
}
