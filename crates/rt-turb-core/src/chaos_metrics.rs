//! Anti-Chaos metrics: Frenet-Serret `tau_t`, `W_K`, `quintic_c2_switch`,
//! `RobustMadAci`, & radius-2 burst detector.

use crate::GridShape;

#[inline]
pub fn frenet_temporal_coherence(prev_du: &[f64], curr_du: &[f64]) -> f64 {
    let (mut dot, mut n1, mut n2) = (0.0, 0.0, 0.0);
    for (&a, &b) in prev_du.iter().zip(curr_du) { dot += a * b; n1 += a * a; n2 += b * b; }
    let den = (n1 * n2).sqrt();
    if den <= 1e-30 { 1.0 } else { (dot / den).clamp(-1.0, 1.0) }
}

#[inline]
pub fn work_to_action_ratio(prev_du: &[f64], curr_du: &[f64]) -> f64 {
    let (mut net2, mut s1, mut s2) = (0.0, 0.0, 0.0);
    for (&a, &b) in prev_du.iter().zip(curr_du) {
        let sum = a + b;
        net2 += sum * sum; s1 += a * a; s2 += b * b;
    }
    let path = s1.sqrt() + s2.sqrt();
    if path <= 1e-30 { 1.0 } else { (net2 / (path * path)).clamp(0.0, 1.0) }
}

#[inline]
pub fn quintic_c2_switch(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
}

#[derive(Debug, Clone)]
pub struct RobustMadAci { window: Vec<f64>, cap: usize }

impl RobustMadAci {
    pub fn new(cap: usize) -> Self { Self { window: Vec::with_capacity(cap.max(5)), cap: cap.max(5) } }
    pub fn observe(&mut self, val: f64) -> f64 {
        if !val.is_finite() { return 0.0; }
        if self.window.len() >= self.cap { self.window.remove(0); }
        self.window.push(val);
        if self.window.len() < 3 { return 0.0; }
        let mut sorted = self.window.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
        devs.sort_by(|a, b| a.total_cmp(b));
        let sigma_mad = 1.4826 * devs[devs.len() / 2];
        if sigma_mad <= 1e-18 { 0.0 } else { (val - med) / sigma_mad }
    }
}

pub fn detect_radius2_burst(g: GridShape, field: &[f64], thresh: f64) -> usize {
    let (nx, ny, nz) = (g.nx, g.ny, g.nz);
    let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
    let mut bursts = 0usize;
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        if field[vid(i, j, k)].abs() <= thresh { continue; }
        let mut hot = 0usize;
        for d in [1usize, 2] {
            if field[vid(i + d, j, k)].abs() > thresh { hot += 1; }
            if field[vid(i, j + d, k)].abs() > thresh { hot += 1; }
            if field[vid(i, j, k + d)].abs() > thresh { hot += 1; }
        }
        if hot >= 2 { bursts += 1; }
    } } }
    bursts
}
