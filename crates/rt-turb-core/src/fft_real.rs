//! Complex arithmetic primitives `C64` and real-to-complex (`R2C`) / `C2R` packing transforms.

use crate::fft_1d::FftPlan1D;

pub type C64 = [f64; 2];

#[inline(always)] pub fn cadd(a: C64, b: C64) -> C64 { [a[0] + b[0], a[1] + b[1]] }
#[inline(always)] pub fn csub(a: C64, b: C64) -> C64 { [a[0] - b[0], a[1] - b[1]] }
#[inline(always)] pub fn cmul(a: C64, b: C64) -> C64 { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }
#[inline(always)] pub fn cscale(a: C64, s: f64) -> C64 { [a[0] * s, a[1] * s] }

#[inline]
pub fn r2c_pack_exec(
    plan: &FftPlan1D, r: &[f64], out: &mut [C64], buf: &mut [C64], scr: &mut [C64], tw_r2c: &[C64], even: bool,
) {
    let nz = r.len();
    if !even {
        for (b, &v) in buf[..nz].iter_mut().zip(r) { *b = [v, 0.0]; }
        plan.exec(&mut buf[..nz], false, scr);
        out[..nz].copy_from_slice(&buf[..nz]);
        return;
    }
    let m = nz / 2;
    for k in 0..m { buf[k] = [r[2 * k], r[2 * k + 1]]; }
    plan.exec(&mut buf[..m], false, scr);
    out[0] = [buf[0][0] + buf[0][1], 0.0];
    out[m] = [buf[0][0] - buf[0][1], 0.0];
    for k in 1..m {
        let (zk, zmk) = (buf[k], buf[m - k]);
        let ze = [0.5 * (zk[0] + zmk[0]), 0.5 * (zk[1] - zmk[1])];
        let zo = [0.5 * (zk[1] + zmk[1]), 0.5 * (zmk[0] - zk[0])];
        out[k] = cadd(ze, cmul(tw_r2c[k], zo));
    }
}

#[inline]
pub fn c2r_unpack_exec(
    plan: &FftPlan1D, inp: &[C64], out: &mut [f64], buf: &mut [C64], scr: &mut [C64], tw_r2c: &[C64], even: bool,
) {
    let nz = out.len();
    if !even {
        buf[..nz].copy_from_slice(&inp[..nz]);
        plan.exec(&mut buf[..nz], true, scr);
        for (o, b) in out.iter_mut().zip(&buf[..nz]) { *o = b[0]; }
        return;
    }
    let m = nz / 2;
    for k in 0..m {
        let (xk, xmk) = (inp[k], inp[m - k]);
        let ze = [0.5 * (xk[0] + xmk[0]), 0.5 * (xk[1] - xmk[1])];
        let d = [0.5 * (xk[0] - xmk[0]), 0.5 * (xk[1] + xmk[1])];
        let zo = cmul([tw_r2c[k][0], -tw_r2c[k][1]], d);
        buf[k] = [ze[0] - zo[1], ze[1] + zo[0]];
    }
    plan.exec(&mut buf[..m], true, scr);
    for k in 0..m {
        out[2 * k] = buf[k][0];
        out[2 * k + 1] = buf[k][1];
    }
}
