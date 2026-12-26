//! Compact `f32` ring-buffer Kolafa ASPC predictor (`12 B/DOF`), Fischer subspace, & EW tol.

#[inline]
pub fn eisenstat_walker_tol(diff_inf: f64, norm_inf: f64) -> f64 {
    (0.1 * diff_inf / (norm_inf + 1e-30)).clamp(1e-14, 1e-2)
}

/// Compact `f32` ring-buffer Kolafa ASPC predictor (`b^(3) = (2.5, -2.0, 0.5)`, `12 B/DOF`).
#[derive(Clone)]
pub struct KolafaAspcPredictor {
    slots: [Vec<f32>; 3],
    head: usize,
    len: usize,
}

impl KolafaAspcPredictor {
    pub fn new(n_edges: usize) -> Self {
        Self { slots: [vec![0.0; n_edges], vec![0.0; n_edges], vec![0.0; n_edges]], head: 0, len: 0 }
    }

    pub fn heap_bytes(&self) -> usize {
        (self.slots[0].capacity() + self.slots[1].capacity() + self.slots[2].capacity()) * 4
    }

    #[inline] fn slot(&self, age: usize) -> &[f32] { &self.slots[(self.head + 3 - 1 - age) % 3] }

    pub fn predict(&self, out: &mut [f64]) -> bool {
        match self.len {
            0 => false,
            1 => { for (o, &a) in out.iter_mut().zip(self.slot(0)) { *o = a as f64; } true }
            2 => {
                let (h1, h0) = (self.slot(0), self.slot(1));
                for ((o, &a), &b) in out.iter_mut().zip(h1).zip(h0) { *o = 2.0 * a as f64 - b as f64; }
                true
            }
            _ => {
                let (h2, h1, h0) = (self.slot(0), self.slot(1), self.slot(2));
                for (((o, &a), &b), &c) in out.iter_mut().zip(h2).zip(h1).zip(h0) {
                    *o = 2.5 * a as f64 - 2.0 * b as f64 + 0.5 * c as f64;
                }
                true
            }
        }
    }

    pub fn push(&mut self, sol: &[f64]) {
        if self.len >= 2 {
            let (s0, s1) = (self.slot(0), self.slot(1));
            let (mut d_new2, mut d_old2) = (0.0_f64, 0.0_f64);
            for ((&x, &a), &b) in sol.iter().zip(s0).zip(s1) {
                let (da, db) = (x - a as f64, a as f64 - b as f64);
                d_new2 += da * da; d_old2 += db * db;
            }
            if d_old2 > 1e-28 && d_new2 > 9.0 * d_old2 { self.len = 0; self.head = 0; }
        }
        for (dst, &v) in self.slots[self.head].iter_mut().zip(sol) { *dst = v as f32; }
        self.head = (self.head + 1) % 3;
        if self.len < 3 { self.len += 1; }
    }
}

/// Fischer A-orthonormal subspace (`m <= 6`) projecting initial PCG guess onto prior pressure history.
#[derive(Clone)]
pub struct FischerSubspace { max_dim: usize, p_vecs: Vec<Vec<f64>>, ap_vecs: Vec<Vec<f64>> }

impl FischerSubspace {
    pub fn new(max_dim: usize) -> Self { Self { max_dim: max_dim.max(1), p_vecs: Vec::new(), ap_vecs: Vec::new() } }
    pub fn heap_bytes(&self) -> usize {
        self.p_vecs.iter().map(|v| v.capacity() * 8).sum::<usize>()
            + self.ap_vecs.iter().map(|v| v.capacity() * 8).sum::<usize>()
    }
    pub fn project_initial(&self, b: &[f64], x0: &mut [f64]) {
        x0.fill(0.0);
        for p in &self.p_vecs {
            let alpha: f64 = p.iter().zip(b).map(|(pi, bi)| pi * bi).sum();
            for (xi, &pi) in x0.iter_mut().zip(p) { *xi += alpha * pi; }
        }
    }
    pub fn update(&mut self, sol: &[f64], ap_fn: impl Fn(&[f64]) -> Vec<f64>) {
        if self.p_vecs.len() >= self.max_dim { self.p_vecs.clear(); self.ap_vecs.clear(); }
        let mut p = sol.to_vec();
        let mut ap = ap_fn(&p);
        for (pj, apj) in self.p_vecs.iter().zip(&self.ap_vecs) {
            let c: f64 = pj.iter().zip(&ap).map(|(a, b)| a * b).sum();
            for i in 0..p.len() { p[i] -= c * pj[i]; ap[i] -= c * apj[i]; }
        }
        let norm2: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if norm2 > 1e-24 {
            let inv = 1.0 / norm2.sqrt();
            for i in 0..p.len() { p[i] *= inv; ap[i] *= inv; }
            self.p_vecs.push(p); self.ap_vecs.push(ap);
        }
    }
}
