//! Anti-Chaos High-k Band Filter: streaming single-pass `f32`
//! (`8 B/DOF`, 0 `curr_du`), strictly gated to `k > k_c`.

use crate::spectral_dec::{SpectralDec, SpectralWorkspace};
use rayon::prelude::*;

pub use crate::chaos_metrics::{
    detect_radius2_burst, frenet_temporal_coherence, quintic_c2_switch, work_to_action_ratio,
    RobustMadAci,
};

/// Streaming `f32` high-k chaos band monitor (`8 B/DOF`, 1 fused parallel pass, strictly `k > k_c`).
#[derive(Debug, Clone)]
pub struct ChaosBandFilter {
    prev_u: Vec<f32>,
    prev_du: Vec<f32>,
    steps_seen: u8,
    aci: RobustMadAci,
    pub last_tau_t: f64,
    pub last_work_action: f64,
    pub last_atten: f64,
}

impl ChaosBandFilter {
    pub fn new(n_edges: usize) -> Self {
        Self {
            prev_u: vec![0.0; n_edges], prev_du: vec![0.0; n_edges], steps_seen: 0,
            aci: RobustMadAci::new(16), last_tau_t: 1.0, last_work_action: 1.0, last_atten: 0.0,
        }
    }

    pub fn heap_bytes(&self) -> usize { (self.prev_u.capacity() + self.prev_du.capacity()) * 4 }

    /// Single-pass streaming observation (`8 B/DOF`), damping ONLY `k > k_c` when chaotic.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_if_chaotic_with_params_ws(
        &mut self, spec: &SpectralDec, u: &mut [f64], k_c: usize,
        c_chaos: f64, max_atten: f64, scratch: &mut [f64], sws: &mut SpectralWorkspace,
    ) -> f64 {
        if self.steps_seen == 0 {
            for (pu, &ui) in self.prev_u.iter_mut().zip(u.iter()) { *pu = ui as f32; }
            self.steps_seen = 1;
            self.last_atten = 0.0;
            return 0.0;
        }
        if self.steps_seen == 1 {
            for ((pu, pd), &ui) in self.prev_u.iter_mut().zip(self.prev_du.iter_mut()).zip(u.iter()) {
                *pd = (ui - *pu as f64) as f32;
                *pu = ui as f32;
            }
            self.steps_seen = 2;
            self.last_atten = 0.0;
            return 0.0;
        }
        let g = spec.grid;
        let (nv, stride) = (g.num_vertices(), g.ny * g.nz);
        let run_chunk = |pu_s: &mut [f32], pd_s: &mut [f32], u_s: &[f64]| -> [f64; 4] {
            let (mut dot, mut n1, mut n2, mut net2) = (0.0, 0.0, 0.0, 0.0);
            for ((pu, pd), &ui) in pu_s.iter_mut().zip(pd_s.iter_mut()).zip(u_s) {
                let (d, p) = (ui - (*pu as f64), *pd as f64);
                dot += p * d; n1 += p * p; n2 += d * d;
                let s = p + d; net2 += s * s;
                *pu = ui as f32; *pd = d as f32;
            }
            [dot, n1, n2, net2]
        };
        let acc = if nv >= 16384 {
            let parts: Vec<[f64; 4]> = self.prev_u.par_chunks_mut(stride)
                .zip(self.prev_du.par_chunks_mut(stride)).zip(u.par_chunks(stride))
                .with_min_len(4).map(|((pu_s, pd_s), u_s)| run_chunk(pu_s, pd_s, u_s)).collect();
            parts.into_iter().fold([0.0; 4], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
        } else {
            run_chunk(&mut self.prev_u, &mut self.prev_du, u)
        };
        let atten = if acc[1] > 1e-30 {
            let den = (acc[1] * acc[2]).sqrt();
            self.last_tau_t = if den <= 1e-30 { 1.0 } else { (acc[0] / den).clamp(-1.0, 1.0) };
            let path = acc[1].sqrt() + acc[2].sqrt();
            self.last_work_action = if path <= 1e-30 { 1.0 } else { (acc[3] / (path * path)).clamp(0.0, 1.0) };
            let chaos_score = (1.0 - self.last_tau_t) * (1.0 - self.last_work_action);
            let z = self.aci.observe(chaos_score);
            let gate = if self.last_tau_t < 0.0 || z > 2.5 {
                1.0 - quintic_c2_switch((chaos_score + (z - 2.0).max(0.0) * 0.15).clamp(0.0, 1.0))
            } else { 0.0 };
            (0.5 * c_chaos * gate).min(max_atten).max(0.0)
        } else { 0.0 };
        if atten > 1e-6 {
            spec.filter_high_k_band_ws(u, k_c, atten, scratch, sws);
            for (pu, &ui) in self.prev_u.iter_mut().zip(u.iter()) { *pu = ui as f32; }
        }
        self.last_atten = atten;
        atten
    }

    pub fn apply_if_chaotic_ws(
        &mut self, spec: &SpectralDec, u: &mut [f64], k_c: usize,
        scratch: &mut [f64], sws: &mut SpectralWorkspace,
    ) -> f64 {
        self.apply_if_chaotic_with_params_ws(spec, u, k_c, 0.5, 0.25, scratch, sws)
    }

    pub fn apply_if_chaotic(&mut self, spec: &SpectralDec, u: &mut [f64], k_c: usize) -> f64 {
        let mut sws = SpectralWorkspace::new(spec.grid);
        let mut scr = vec![0.0; u.len()];
        self.apply_if_chaotic_ws(spec, u, k_c, &mut scr, &mut sws)
    }
}
