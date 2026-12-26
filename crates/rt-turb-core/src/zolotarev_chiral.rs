//! Exact Nakatsukasa-Freund AGM Zolotarev rational sgn(C) + matrix-free
//! complex-symmetric COCG solver for (K_curl - i*sigma_j*star1) z_j = star1*w (zero star1^{-1}).

use crate::sparse_mat::CsrMat;

#[derive(Debug, Clone, Copy, Default)]
struct C64 { re: f64, im: f64 }

impl C64 {
    #[inline] fn new(re: f64, im: f64) -> Self { Self { re, im } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline] fn mul(self, o: Self) -> Self { Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re) }
    #[inline] fn div(self, o: Self) -> Self {
        let d = (o.re * o.re + o.im * o.im).max(1e-30);
        Self::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
    #[inline] fn norm2(self) -> f64 { self.re * self.re + self.im * self.im }
}

fn jacobi_sn_cn_k(u: f64, k: f64) -> (f64, f64, f64) {
    let (mut a, mut b, mut c) = (vec![1.0_f64], vec![(1.0 - k * k).max(0.0).sqrt()], vec![k]);
    while c.last().copied().unwrap_or(0.0).abs() > 1e-15 && a.len() < 24 {
        let (&al, &bl) = (a.last().unwrap(), b.last().unwrap());
        c.push(0.5 * (al - bl)); a.push(0.5 * (al + bl)); b.push((al * bl).sqrt());
    }
    let n = a.len() - 1;
    let mut phi = (1u64 << n) as f64 * a[n] * u;
    for i in (1..=n).rev() { phi = 0.5 * (phi + ((c[i] / a[i]) * phi.sin()).clamp(-1.0, 1.0).asin()); }
    (phi.sin(), phi.cos(), std::f64::consts::FRAC_PI_2 / a[n])
}

#[derive(Debug, Clone)]
pub struct ZolotarevSgnTable {
    pub scale_d: f64,
    pub poles_sq: Vec<f64>,
    pub residues: Vec<f64>,
}

impl ZolotarevSgnTable {
    pub fn build(a_min: f64, b_max: f64, m_poles: usize) -> Self {
        assert!(a_min > 0.0 && b_max > a_min);
        let m = m_poles.clamp(6, 12);
        let kp = a_min / b_max;
        let k = (1.0 - kp * kp).max(0.0).sqrt();
        let (_, _, k_ell) = jacobi_sn_cn_k(0.0, k);
        let cs: Vec<f64> = (1..=(2 * m)).map(|j| {
            let (sn, cn, _) = jacobi_sn_cn_k(j as f64 * k_ell / (2 * m) as f64, k);
            let v = a_min * sn / cn; v * v
        }).collect();
        let poles_sq: Vec<f64> = (0..m).map(|j| cs[2 * j]).collect();
        let zeros_sq: Vec<f64> = (0..(m - 1)).map(|j| cs[2 * j + 1]).collect();
        let residues: Vec<f64> = (0..m).map(|i| {
            let mut r = 1.0;
            for &z in &zeros_sq { r *= z - poles_sq[i]; }
            for (j, &pj) in poles_sq.iter().enumerate() { if j != i { r /= pj - poles_sq[i]; } }
            r
        }).collect();
        let raw = |v: f64| v * residues.iter().zip(&poles_sq).map(|(r, p)| r / (v * v + p)).sum::<f64>();
        Self { scale_d: 2.0 / (raw(a_min) + raw(b_max)), poles_sq, residues }
    }

    #[inline]
    pub fn eval_scalar(&self, x: f64) -> f64 {
        self.scale_d * x * self.residues.iter().zip(&self.poles_sq).map(|(r, p)| r / (x * x + p)).sum::<f64>()
    }

    /// Matrix-free chiral splitting w_perp = w_+ + w_- via COCG on (K - i*sigma_j*M) z_j = M w.
    pub fn chiral_split(&self, k_csr: &CsrMat, star1: &[f64], w_perp: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = w_perp.len();
        let rhs: Vec<f64> = w_perp.iter().zip(star1).map(|(w, s)| w * s).collect();
        let mut sgn_w = vec![0.0; n];
        for (&p_sq, &res) in self.poles_sq.iter().zip(&self.residues) {
            let z_re = solve_shifted_cocg(k_csr, star1, p_sq.sqrt(), &rhs, 80);
            for (s, zr) in sgn_w.iter_mut().zip(z_re) { *s += self.scale_d * res * zr; }
        }
        let w_pos: Vec<f64> = w_perp.iter().zip(&sgn_w).map(|(w, s)| 0.5 * (w + s)).collect();
        let w_neg: Vec<f64> = w_perp.iter().zip(&sgn_w).map(|(w, s)| 0.5 * (w - s)).collect();
        (w_pos, w_neg)
    }
}

/// Complex-symmetric COCG solving (K - i*sigma*M) z = b without inverting M (returns Re(z)).
fn solve_shifted_cocg(k: &CsrMat, m: &[f64], sigma: f64, b: &[f64], max_it: usize) -> Vec<f64> {
    let n = b.len();
    let b_norm2: f64 = b.iter().map(|v| v * v).sum();
    if b_norm2 <= 1e-30 { return vec![0.0; n]; }
    let mut z = vec![C64::default(); n];
    let mut r: Vec<C64> = b.iter().map(|&v| C64::new(v, 0.0)).collect();
    let mut p = r.clone();
    let nc_dot = |u: &[C64], v: &[C64]| u.iter().zip(v).fold(C64::default(), |a, (&x, &y)| a.add(x.mul(y)));
    let mut rho = nc_dot(&r, &r);
    let mut q = vec![C64::default(); n];
    for _ in 0..max_it {
        let res2: f64 = r.iter().map(|v| v.norm2()).sum();
        if res2 <= 1e-22 * b_norm2 || rho.norm2() <= 1e-36 { break; }
        for i in 0..n {
            let (mut kr, mut ki) = (0.0, 0.0);
            for idx in k.row_ptr[i]..k.row_ptr[i + 1] {
                let (val, pj) = (k.vals[idx], p[k.col_idx[idx]]);
                kr += val * pj.re; ki += val * pj.im;
            }
            // (K - i*sigma*M) p = (K*p_re + sigma*M*p_im) + i*(K*p_im - sigma*M*p_re)
            q[i] = C64::new(kr + sigma * m[i] * p[i].im, ki - sigma * m[i] * p[i].re);
        }
        let alpha = rho.div(nc_dot(&p, &q));
        for i in 0..n { z[i] = z[i].add(alpha.mul(p[i])); r[i] = r[i].sub(alpha.mul(q[i])); }
        let rho_new = nc_dot(&r, &r);
        let beta = rho_new.div(rho);
        for i in 0..n { p[i] = r[i].add(beta.mul(p[i])); }
        rho = rho_new;
    }
    z.into_iter().map(|c| c.re).collect()
}

pub fn zolotarev_sign_scalar(x: f64, a_min: f64, b_max: f64, m_poles: usize) -> f64 {
    ZolotarevSgnTable::build(a_min, b_max, m_poles).eval_scalar(x)
}
