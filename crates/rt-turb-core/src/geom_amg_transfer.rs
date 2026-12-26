//! Separable 1D full-weighting restriction `R = P_lin^T` & linear prolongation `P_lin` in `f32`.

#[inline] fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] fn wm(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }

/// Separable exact full-weighting restriction `R = P_lin^T` (or sum-collapse for odd dim -> 1).
pub fn restrict_3d_f32(f_dims: [usize; 3], c_dims: [usize; 3], coarsen: [u8; 3], src: &[f32], dst: &mut [f32], tmp: &mut [f32], stage: &mut [f32]) {
    let ([nx, ny, nz], [cnx, cny, cnz]) = (f_dims, c_dims);
    let (mut cur_d, mut a_buf, mut use_tmp) = (f_dims, src, false);
    if coarsen[2] != 0 {
        let out = &mut tmp[..cur_d[0] * cur_d[1] * cnz];
        for ij in 0..(cur_d[0] * cur_d[1]) {
            let (rf, rc) = (ij * nz, ij * cnz);
            if coarsen[2] == 2 {
                for kc in 0..cnz {
                    let kf = 2 * kc;
                    out[rc + kc] = 0.5 * a_buf[rf + wm(kf, nz)] + a_buf[rf + kf] + 0.5 * a_buf[rf + wp(kf, nz)];
                }
            } else { out[rc] = a_buf[rf..rf + nz].iter().sum(); }
        }
        cur_d[2] = cnz;
        use_tmp = true;
    }
    if coarsen[1] != 0 {
        let inp: &[f32] = if use_tmp { &tmp[..cur_d[0] * cur_d[1] * cur_d[2]] } else { a_buf };
        let cz = cur_d[2];
        let out = &mut stage[..cur_d[0] * cny * cz];
        for i in 0..cur_d[0] {
            if coarsen[1] == 2 {
                for jc in 0..cny {
                    let jf = 2 * jc;
                    let (rm, r0, rp, rc) = ((i * ny + wm(jf, ny)) * cz, (i * ny + jf) * cz, (i * ny + wp(jf, ny)) * cz, (i * cny + jc) * cz);
                    for k in 0..cz { out[rc + k] = 0.5 * inp[rm + k] + inp[r0 + k] + 0.5 * inp[rp + k]; }
                }
            } else {
                let rc = i * cz;
                out[rc..rc + cz].fill(0.0);
                for j in 0..ny { for k in 0..cz { out[rc + k] += inp[(i * ny + j) * cz + k]; } }
            }
        }
        cur_d[1] = cny;
        a_buf = &stage[..cur_d[0] * cur_d[1] * cur_d[2]];
        use_tmp = false;
    }
    let inp: &[f32] = if use_tmp { &tmp[..cur_d[0] * cur_d[1] * cur_d[2]] } else { a_buf };
    let slab = cur_d[1] * cur_d[2];
    if coarsen[0] != 0 {
        if coarsen[0] == 2 {
            for ic in 0..cnx {
                let if_ = 2 * ic;
                let (rm, r0, rp, rc) = (wm(if_, nx) * slab, if_ * slab, wp(if_, nx) * slab, ic * slab);
                for m in 0..slab { dst[rc + m] = 0.5 * inp[rm + m] + inp[r0 + m] + 0.5 * inp[rp + m]; }
            }
        } else {
            dst[..slab].fill(0.0);
            for i in 0..nx { for m in 0..slab { dst[m] += inp[i * slab + m]; } }
        }
    } else { dst[..cnx * slab].copy_from_slice(&inp[..cnx * slab]); }
}

/// Separable exact linear prolongation `x_fine += P_lin * e_coarse`.
pub fn prolong_add_3d_f32(c_dims: [usize; 3], f_dims: [usize; 3], coarsen: [u8; 3], src: &[f32], dst: &mut [f32], tmp: &mut [f32], stage: &mut [f32]) {
    let ([cnx, cny, cnz], [nx, ny, nz]) = (c_dims, f_dims);
    let (mut cur_d, mut inp, mut in_tmp) = (c_dims, src, false);
    if coarsen[0] != 0 {
        let slab = cur_d[1] * cur_d[2];
        let out = &mut tmp[..nx * slab];
        if coarsen[0] == 2 {
            for ic in 0..cnx {
                let ip = wp(ic, cnx);
                let (r0, r1, e0, e1) = (ic * slab, ip * slab, (2 * ic) * slab, (2 * ic + 1) * slab);
                for m in 0..slab { out[e0 + m] = inp[r0 + m]; out[e1 + m] = 0.5 * (inp[r0 + m] + inp[r1 + m]); }
            }
        } else { for i in 0..nx { out[i * slab..(i + 1) * slab].copy_from_slice(&inp[..slab]); } }
        cur_d[0] = nx;
        in_tmp = true;
    }
    if coarsen[1] != 0 {
        let cur_in: &[f32] = if in_tmp { &tmp[..cur_d[0] * cur_d[1] * cur_d[2]] } else { inp };
        let cz = cur_d[2];
        let out = &mut stage[..cur_d[0] * ny * cz];
        for i in 0..cur_d[0] {
            if coarsen[1] == 2 {
                for jc in 0..cny {
                    let jp = wp(jc, cny);
                    let (r0, r1, e0, e1) = ((i * cny + jc) * cz, (i * cny + jp) * cz, (i * ny + 2 * jc) * cz, (i * ny + 2 * jc + 1) * cz);
                    for k in 0..cz { out[e0 + k] = cur_in[r0 + k]; out[e1 + k] = 0.5 * (cur_in[r0 + k] + cur_in[r1 + k]); }
                }
            } else { for j in 0..ny { out[(i * ny + j) * cz..(i * ny + j + 1) * cz].copy_from_slice(&cur_in[i * cz..(i + 1) * cz]); } }
        }
        cur_d[1] = ny;
        inp = &stage[..cur_d[0] * cur_d[1] * cur_d[2]];
        in_tmp = false;
    }
    let cur_in: &[f32] = if in_tmp { &tmp[..cur_d[0] * cur_d[1] * cur_d[2]] } else { inp };
    if coarsen[2] != 0 {
        for ij in 0..(nx * ny) {
            let (rc, rf) = (ij * cnz, ij * nz);
            if coarsen[2] == 2 {
                for kc in 0..cnz {
                    let kp = wp(kc, cnz);
                    dst[rf + 2 * kc] += cur_in[rc + kc];
                    dst[rf + 2 * kc + 1] += 0.5 * (cur_in[rc + kc] + cur_in[rc + kp]);
                }
            } else { let v = cur_in[rc]; for k in 0..nz { dst[rf + k] += v; } }
        }
    } else { for (d, &s) in dst.iter_mut().zip(cur_in) { *d += s; } }
}
