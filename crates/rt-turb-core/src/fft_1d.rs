//! Precomputed 1D radix-2 FFT + zero-mul `len=2, 4` specialized stages + DFT fallback.

use crate::fft_real::{c2r_unpack_exec, r2c_pack_exec};
use std::f64::consts::PI;

pub use crate::fft_real::{cadd, cmul, cscale, csub, C64};

/// Precomputed 1D FFT plan with bit-reversal table and flat per-stage twiddles (0-mul stages 2 & 4).
#[derive(Clone)]
pub struct FftPlan1D {
    n: usize,
    pow2: bool,
    bitrev: Vec<usize>,
    tw_fwd: Vec<C64>,
    tw_inv: Vec<C64>,
}

impl FftPlan1D {
    pub fn new(n: usize) -> Self {
        let pow2 = n.is_power_of_two();
        let mut bitrev = vec![0usize; n];
        let (mut tw_fwd, mut tw_inv) = (Vec::new(), Vec::new());
        if pow2 && n > 1 {
            let bits = n.trailing_zeros();
            for (i, br) in bitrev.iter_mut().enumerate() { *br = i.reverse_bits() >> (usize::BITS - bits); }
            let mut len = 8;
            while len <= n {
                let half = len >> 1;
                for k in 0..half {
                    let ang = 2.0 * PI * k as f64 / len as f64;
                    let (c, s) = (ang.cos(), ang.sin());
                    tw_fwd.push([c, -s]);
                    tw_inv.push([c, s]);
                }
                len <<= 1;
            }
        } else if !pow2 && n > 1 {
            tw_fwd.reserve(n * n);
            tw_inv.reserve(n * n);
            for k in 0..n {
                for t in 0..n {
                    let ang = 2.0 * PI * (k * t) as f64 / n as f64;
                    let (c, s) = (ang.cos(), ang.sin());
                    tw_fwd.push([c, -s]);
                    tw_inv.push([c, s]);
                }
            }
        }
        Self { n, pow2, bitrev, tw_fwd, tw_inv }
    }

    pub fn heap_bytes(&self) -> usize {
        self.bitrev.capacity() * std::mem::size_of::<usize>()
            + (self.tw_fwd.capacity() + self.tw_inv.capacity()) * std::mem::size_of::<C64>()
    }

    #[inline]
    pub fn exec(&self, buf: &mut [C64], inverse: bool, scr: &mut [C64]) {
        let n = self.n;
        if n <= 1 { return; }
        let tw = if inverse { &self.tw_inv } else { &self.tw_fwd };
        if self.pow2 {
            for (i, &j) in self.bitrev.iter().enumerate() { if i < j { buf.swap(i, j); } }
            for i in (0..n).step_by(2) {
                let (u, v) = (buf[i], buf[i + 1]);
                buf[i] = cadd(u, v);
                buf[i + 1] = csub(u, v);
            }
            if n >= 4 {
                if inverse {
                    for i in (0..n).step_by(4) {
                        let (a, b, c, d) = (buf[i], buf[i + 1], buf[i + 2], buf[i + 3]);
                        let id = [-d[1], d[0]];
                        buf[i] = cadd(a, c); buf[i + 2] = csub(a, c);
                        buf[i + 1] = cadd(b, id); buf[i + 3] = csub(b, id);
                    }
                } else {
                    for i in (0..n).step_by(4) {
                        let (a, b, c, d) = (buf[i], buf[i + 1], buf[i + 2], buf[i + 3]);
                        let md = [d[1], -d[0]];
                        buf[i] = cadd(a, c); buf[i + 2] = csub(a, c);
                        buf[i + 1] = cadd(b, md); buf[i + 3] = csub(b, md);
                    }
                }
            }
            let (mut len, mut off) = (8usize, 0usize);
            while len <= n {
                let half = len >> 1;
                let stw = &tw[off..off + half];
                for i in (0..n).step_by(len) {
                    for k in 0..half {
                        let u = buf[i + k];
                        let v = cmul(buf[i + k + half], stw[k]);
                        buf[i + k] = cadd(u, v);
                        buf[i + k + half] = csub(u, v);
                    }
                }
                off += half;
                len <<= 1;
            }
        } else {
            for (k, sk) in scr.iter_mut().enumerate().take(n) {
                let row = &tw[k * n..(k + 1) * n];
                let mut acc = [0.0, 0.0];
                for (&bt, &w) in buf.iter().zip(row) { acc = cadd(acc, cmul(bt, w)); }
                *sk = acc;
            }
            buf.copy_from_slice(&scr[..n]);
        }
    }

    #[inline]
    pub fn r2c(&self, r: &[f64], out: &mut [C64], buf: &mut [C64], scr: &mut [C64], tw_r2c: &[C64], even: bool) {
        r2c_pack_exec(self, r, out, buf, scr, tw_r2c, even);
    }

    #[inline]
    pub fn c2r(&self, inp: &[C64], out: &mut [f64], buf: &mut [C64], scr: &mut [C64], tw_r2c: &[C64], even: bool) {
        c2r_unpack_exec(self, inp, out, buf, scr, tw_r2c, even);
    }
}
