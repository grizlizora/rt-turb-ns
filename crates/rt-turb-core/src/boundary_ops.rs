//! Momentum quantization, physical-to-cochain injection, immersed Brinkman masks, & TGV init.

use crate::dec_topology::PeriodicDecComplex;
use crate::{GridShape, HodgeDiag};

/// Fixed-point momentum quantization scale (2^36 ~ 6.87e10) exposing real leaks > 1e-10.
pub const MOM_SCALE_I128: f64 = (1_u128 << 36) as f64;

#[inline]
pub fn quantize_mom_sum_i128(sum: f64) -> i128 { (sum * MOM_SCALE_I128).round_ties_even() as i128 }

/// Compute real total discrete momentum directly from edge 1-cochain `u` and `HodgeDiag` `star1`.
pub fn quantized_momentum_hodge(u: &[f64], star1: &HodgeDiag) -> i128 {
    let sum: f64 = match star1 {
        HodgeDiag::Uniform(w, nv) => (0..3).map(|a| w[a] * u[a * nv..(a + 1) * nv].iter().sum::<f64>()).sum(),
        HodgeDiag::Variable(v) => u.iter().zip(v).map(|(ui, si)| ui * si).sum(),
    };
    quantize_mom_sum_i128(sum)
}

/// Legacy slice wrapper for tests passing `&[f64]`.
pub fn quantized_momentum_i128(u: &[f64], star1: &[f64]) -> i128 {
    quantize_mom_sum_i128(u.iter().zip(star1).map(|(ui, si)| ui * si).sum())
}

/// Convert physical velocity vector `(3 * Nv)` into edge 1-cochain integrals `u_bar_a * h_a`.
pub fn physical_to_edge_cochain(grid: GridShape, u_phys: &[f64]) -> Vec<f64> {
    let nv = grid.num_vertices();
    assert_eq!(u_phys.len(), 3 * nv, "Expected 3*Nx*Ny*Nz physical velocity entries");
    let hs = [grid.hx(), grid.hy(), grid.hz()];
    let mut edges = vec![0.0; 3 * nv];
    for (a, &ha) in hs.iter().enumerate() {
        for v in 0..nv { edges[a * nv + v] = u_phys[a * nv + v] * ha; }
    }
    edges
}

/// Build an immersed-boundary Brinkman solid edge mask from an STL AABB `(bmin, bmax)`.
pub fn build_obstacle_edge_mask(dec: &PeriodicDecComplex, bmin: [f64; 3], bmax: [f64; 3]) -> Vec<bool> {
    let (nx, ny, nz) = (dec.grid.nx, dec.grid.ny, dec.grid.nz);
    let (lx, ly, lz) = (dec.grid.lx, dec.grid.ly, dec.grid.lz);
    let (hx, hy, hz) = (dec.grid.hx(), dec.grid.hy(), dec.grid.hz());
    let span = [(bmax[0] - bmin[0]).abs(), (bmax[1] - bmin[1]).abs(), (bmax[2] - bmin[2]).abs()];
    let max_span = span[0].max(span[1]).max(span[2]);
    let mut mask = vec![false; dec.grid.num_edges()];
    if max_span <= 1e-12 { return mask; }
    let in_domain = bmin[0] >= 0.0 && bmax[0] <= lx && bmin[1] >= 0.0 && bmax[1] <= ly
        && bmin[2] >= 0.0 && bmax[2] <= lz && span[0] >= hx && span[1] >= hy && span[2] >= hz;
    let (lo, hi) = if in_domain {
        (bmin, bmax)
    } else {
        let scale = 0.42 * lx.min(ly).min(lz) / max_span;
        let half = [(0.5 * span[0] * scale).max(0.6 * hx), (0.5 * span[1] * scale).max(0.6 * hy), (0.5 * span[2] * scale).max(0.6 * hz)];
        ([0.5 * lx - half[0], 0.5 * ly - half[1], 0.5 * lz - half[2]],
         [0.5 * lx + half[0], 0.5 * ly + half[1], 0.5 * lz + half[2]])
    };
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        let coords = [
            ((i as f64 + 0.5) * hx, j as f64 * hy, k as f64 * hz),
            (i as f64 * hx, (j as f64 + 0.5) * hy, k as f64 * hz),
            (i as f64 * hx, j as f64 * hy, (k as f64 + 0.5) * hz),
        ];
        for (a, &(x, y, z)) in coords.iter().enumerate() {
            if x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2] {
                mask[dec.eid(a, i, j, k)] = true;
            }
        }
    } } }
    mask
}

/// Apply Brinkman volume-penalization damping inside immersed solid edges before projection,
/// returning `(solid_edge_count, integrated_force [Fx, Fy, Fz])` via exact momentum transfer.
pub fn apply_brinkman_penalization(u: &mut [f64], star1: &HodgeDiag, mask: &[bool], dt: f64, eta_brinkman: f64) -> (usize, [f64; 3]) {
    if mask.is_empty() || dt <= 0.0 { return (0, [0.0; 3]); }
    let damp = (-dt / eta_brinkman.max(1e-6)).exp();
    let (nv, inv_dt) = (u.len() / 3, 1.0 / dt);
    let (mut count, mut force) = (0usize, [0.0; 3]);
    for (a, f_slot) in force.iter_mut().enumerate() {
        let (mut fa, base) = (0.0_f64, a * nv);
        for v in 0..nv {
            let e = base + v;
            if mask[e] {
                let u_old = u[e];
                let u_new = u_old * damp;
                u[e] = u_new;
                fa += star1[e] * (u_old - u_new);
                count += 1;
            }
        }
        *f_slot = fa * inv_dt;
    }
    (count, force)
}

/// Build exact edge-midpoint 3D Taylor-Green Vortex (TGV) 1-cochain (`div(u) == 0.0` before projection!).
pub fn build_tgv_edges(dec: &PeriodicDecComplex) -> Vec<f64> {
    let g = dec.grid;
    let (hx, hy, hz) = (g.hx(), g.hy(), g.hz());
    let mut u = vec![0.0; g.num_edges()];
    for i in 0..g.nx { for j in 0..g.ny { for k in 0..g.nz {
        let (x, y, z) = (i as f64 * hx, j as f64 * hy, k as f64 * hz);
        u[dec.eid(0, i, j, k)] = (x + 0.5 * hx).sin() * y.cos() * z.cos() * hx;
        u[dec.eid(1, i, j, k)] = -x.cos() * (y + 0.5 * hy).sin() * z.cos() * hy;
    } } }
    u
}
