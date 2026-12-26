//! Sparse LTS brick vorticity metrics, `round_ties_even` `i128` quantizer, & bitmask `RadixQueue`.

use crate::brick_tree::{brick_index_of, BrickTree};
use crate::GridShape;

pub(crate) const REFLUX_SCALE_I128: f64 = (1_u128 << 40) as f64;

#[inline]
pub fn quantize_ties_even_i128(val: f64) -> i128 { (val * REFLUX_SCALE_I128).round_ties_even() as i128 }

/// Compute real per-brick `(vorticity_stiffness, vorticity_flatness, has_obstacle)` directly from
/// `omega = d1(u)` (3*Nv) and `obstacle_mask` (true vorticity flatness threshold `5/3`).
pub fn compute_brick_metrics(
    tree: &BrickTree, g: GridShape, omega: &[f64], obstacle_mask: &[bool],
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let [bx, by, bz] = tree.dims;
    let (nb, nv, has_mask) = (tree.num_bricks(), g.num_vertices(), !obstacle_mask.is_empty());
    let (inv_a0, inv_a1, inv_a2) = (1.0 / (g.hy() * g.hz()), 1.0 / (g.hx() * g.hz()), 1.0 / (g.hx() * g.hy()));
    let (mut stiff, mut m2, mut m4, mut cnt, mut has_obs) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![0usize; nb], vec![false; nb]);
    for i in 0..g.nx {
        let bi = brick_index_of(i, g.nx, bx);
        for j in 0..g.ny {
            let bj = brick_index_of(j, g.ny, by);
            for k in 0..g.nz {
                let bk = brick_index_of(k, g.nz, bz);
                let (b, v) = (tree.idx(bi, bj, bk), (i * g.ny + j) * g.nz + k);
                let (wx, wy, wz) = (omega[v] * inv_a0, omega[nv + v] * inv_a1, omega[2 * nv + v] * inv_a2);
                let w2 = wx * wx + wy * wy + wz * wz;
                let wmag = w2.sqrt();
                if wmag > stiff[b] { stiff[b] = wmag; }
                m2[b] += w2; m4[b] += w2 * w2; cnt[b] += 1;
                if has_mask && (obstacle_mask[v] || obstacle_mask[nv + v] || obstacle_mask[2 * nv + v]) { has_obs[b] = true; }
            }
        }
    }
    let flat: Vec<f64> = (0..nb).map(|b| {
        let c = cnt[b].max(1) as f64;
        let v2 = m2[b] / c;
        if v2 <= 1e-24 { 1.0 } else { (m4[b] / c) / (v2 * v2) }
    }).collect();
    (stiff, flat, has_obs)
}

/// Reusable 33-bucket bitmask-indexed monotonic radix queue (`O(1)` clear via `nonempty_mask`).
#[derive(Debug, Clone)]
pub struct RadixQueue {
    buckets: Vec<Vec<(u32, usize)>>,
    nonempty_mask: u64,
    pub min_tick: u32,
}

impl RadixQueue {
    pub fn new() -> Self { Self { buckets: vec![Vec::new(); 33], nonempty_mask: 0, min_tick: 0 } }
    pub fn is_empty(&self) -> bool { self.nonempty_mask == 0 }

    pub fn clear(&mut self) {
        let mut m = self.nonempty_mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            self.buckets[b].clear();
            m &= m - 1;
        }
        self.nonempty_mask = 0;
        self.min_tick = 0;
    }

    #[inline]
    fn bucket_idx(&self, tick: u32) -> usize {
        let diff = tick ^ self.min_tick;
        if diff == 0 { 0 } else { (32 - diff.leading_zeros()) as usize }
    }

    pub fn push(&mut self, tick: u32, brick_id: usize) {
        let t = tick.max(self.min_tick);
        let b = self.bucket_idx(t);
        self.buckets[b].push((t, brick_id));
        self.nonempty_mask |= 1u64 << b;
    }

    pub fn pop_min(&mut self) -> Option<(u32, usize)> {
        if self.nonempty_mask == 0 { return None; }
        let b = self.nonempty_mask.trailing_zeros() as usize;
        if b == 0 {
            let item = self.buckets[0].pop();
            if self.buckets[0].is_empty() { self.nonempty_mask &= !1u64; }
            return item;
        }
        let items = std::mem::take(&mut self.buckets[b]);
        self.nonempty_mask &= !(1u64 << b);
        self.min_tick = items.iter().map(|&(t, _)| t).min().unwrap_or(self.min_tick);
        for (t, id) in items { self.push(t, id); }
        self.pop_min()
    }
}
impl Default for RadixQueue { fn default() -> Self { Self::new() } }
