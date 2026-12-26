//! Genuine 3D (n^3) D3Q19 LBM/BDNK Chapman-Enskog Hermite lifting of the full
//! 5D traceless stress slot Pi_0^neq (including off-diagonal sxy, sxz, syz) across a 3D seam.

pub const D3Q19_C: [[i8; 3]; 19] = [
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
];

pub const D3Q19_W: [f64; 19] = [
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];

#[inline]
pub fn is_bdnk_causal(alpha_bdnk: f64) -> bool { alpha_bdnk >= 4.0 / 3.0 - 1e-12 }

/// D3Q19 equilibrium f_i^{eq}(rho, u) + Chapman-Enskog 5D traceless stress lift Pi_0^neq.
pub fn lift_d3q19_hermite(
    rho: f64, u: [f64; 3], strain_sym0: [f64; 5], tau: f64, include_pi_neq: bool,
) -> [f64; 19] {
    let cs2 = 1.0 / 3.0;
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let (sxx, syy, szz) = (strain_sym0[0], strain_sym0[1], -(strain_sym0[0] + strain_sym0[1]));
    let (sxy, sxz, syz) = (strain_sym0[2], strain_sym0[3], strain_sym0[4]);
    let scale_pi = if include_pi_neq { -2.0 * rho * cs2 * tau } else { 0.0 };
    let mut f = [0.0; 19];
    for q in 0..19 {
        let (cx, cy, cz) = (D3Q19_C[q][0] as f64, D3Q19_C[q][1] as f64, D3Q19_C[q][2] as f64);
        let cu = cx * u[0] + cy * u[1] + cz * u[2];
        let f_eq = D3Q19_W[q] * rho * (1.0 + cu / cs2 + 0.5 * (cu * cu) / (cs2 * cs2) - 0.5 * u2 / cs2);
        let h_dot_s = (cx * cx - cs2) * sxx + (cy * cy - cs2) * syy + (cz * cz - cs2) * szz
            + 2.0 * (cx * cy * sxy + cx * cz * sxz + cy * cz * syz);
        f[q] = f_eq + D3Q19_W[q] * (0.5 / (cs2 * cs2)) * (scale_pi * h_dot_s);
    }
    f
}

#[inline]
fn idx3(i: usize, j: usize, k: usize, n: usize) -> usize { (i * n + j) * n + k }

fn moments_3d(f: &[f64; 19]) -> (f64, [f64; 3]) {
    let (mut rho, mut ux, mut uy, mut uz) = (0.0, 0.0, 0.0, 0.0);
    for q in 0..19 {
        let fq = f[q];
        rho += fq;
        ux += fq * D3Q19_C[q][0] as f64;
        uy += fq * D3Q19_C[q][1] as f64;
        uz += fq * D3Q19_C[q][2] as f64;
    }
    (rho, [ux / rho, uy / rho, uz / rho])
}

/// Genuine 3D D3Q19 collide-and-stream along all 3 axes (cx, cy, cz).
fn bgk_collide_stream_3d(pop: &mut [[f64; 19]], next: &mut [[f64; 19]], n: usize, tau: f64) {
    for i in 0..n { for j in 0..n { for k in 0..n {
        let id = idx3(i, j, k, n);
        let (rho, u) = moments_3d(&pop[id]);
        let feq = lift_d3q19_hermite(rho, u, [0.0; 5], tau, false);
        for q in 0..19 {
            let fp = pop[id][q] - (pop[id][q] - feq[q]) / tau;
            let ni = (i as isize + D3Q19_C[q][0] as isize).rem_euclid(n as isize) as usize;
            let nj = (j as isize + D3Q19_C[q][1] as isize).rem_euclid(n as isize) as usize;
            let nk = (k as isize + D3Q19_C[q][2] as isize).rem_euclid(n as isize) as usize;
            next[idx3(ni, nj, nk, n)][q] = fp;
        }
    } } }
    pop.copy_from_slice(next);
}

/// Measure 3D acoustic echo across a 3D DEC <-> 6D LBM seam on a true 3D swirling vortex
/// with non-zero off-diagonal strain components (sxy, sxz, syz != 0).
pub fn measure_lbm_acoustic_echo(n: usize, mach: f64, tau: f64, steps: usize, lift_neq: bool) -> f64 {
    let cs = (1.0_f64 / 3.0).sqrt();
    let u0 = mach * cs;
    let kw = std::f64::consts::TAU / n as f64;
    let mut ref_pop = vec![[0.0; 19]; n * n * n];
    for i in 0..n { for j in 0..n { for k in 0..n {
        let (x, y, z) = (i as f64 * kw, j as f64 * kw, k as f64 * kw);
        // Exact 45-deg rotated 3D Taylor-Green Vortex: periodic on T^3, exact 3D pressure balance,
        // and ALL 5 traceless strain components (S_xx, S_yy, S_xy, S_xz, S_yz) strictly non-zero!
        let (xp, yp) = (x + y, x - y);
        let ut = u0 * xp.sin() * yp.cos() * z.cos();
        let vt = -u0 * xp.cos() * yp.sin() * z.cos();
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let (ux, uy, uz) = (inv_s2 * (ut + vt), inv_s2 * (ut - vt), 0.0);
        let p_tgv = (u0 * u0 / 16.0) * ((2.0 * xp).cos() + (2.0 * yp).cos()) * ((2.0 * z).cos() + 2.0);
        let rho = 1.0 + p_tgv / (cs * cs);
        ref_pop[idx3(i, j, k, n)] = lift_d3q19_hermite(rho, [ux, uy, uz], [0.0; 5], tau, false);
    } } }
    let mut scratch = vec![[0.0; 19]; n * n * n];
    for _ in 0..8 { bgk_collide_stream_3d(&mut ref_pop, &mut scratch, n, tau); }
    let mut test_pop = ref_pop.clone();
    let mut vel = vec![[0.0; 3]; n * n * n];
    let mut rhos = vec![1.0; n * n * n];
    for id in 0..(n * n * n) { let (r, u) = moments_3d(&ref_pop[id]); rhos[id] = r; vel[id] = u; }
    let d4 = |v_p2: f64, v_p1: f64, v_m1: f64, v_m2: f64| (-v_p2 + 8.0 * v_p1 - 8.0 * v_m1 + v_m2) / 12.0;
    for i in (n / 2)..n { for j in 0..n { for k in 0..n {
        let id = idx3(i, j, k, n);
        let (ip1, ip2, im1, im2) = ((i + 1) % n, (i + 2) % n, (i + n - 1) % n, (i + n - 2) % n);
        let (jp1, jp2, jm1, jm2) = ((j + 1) % n, (j + 2) % n, (j + n - 1) % n, (j + n - 2) % n);
        let (kp1, kp2, km1, km2) = ((k + 1) % n, (k + 2) % n, (k + n - 1) % n, (k + n - 2) % n);
        let dx = |c| d4(vel[idx3(ip2, j, k, n)][c], vel[idx3(ip1, j, k, n)][c], vel[idx3(im1, j, k, n)][c], vel[idx3(im2, j, k, n)][c]);
        let dy = |c| d4(vel[idx3(i, jp2, k, n)][c], vel[idx3(i, jp1, k, n)][c], vel[idx3(i, jm1, k, n)][c], vel[idx3(i, jm2, k, n)][c]);
        let dz = |c| d4(vel[idx3(i, j, kp2, n)][c], vel[idx3(i, j, kp1, n)][c], vel[idx3(i, j, km1, n)][c], vel[idx3(i, j, km2, n)][c]);
        let (dux_dx, duy_dy, duz_dz) = (dx(0), dy(1), dz(2));
        let tr3 = (dux_dx + duy_dy + duz_dz) / 3.0;
        let s0 = [dux_dx - tr3, duy_dy - tr3, 0.5 * (dy(0) + dx(1)), 0.5 * (dz(0) + dx(2)), 0.5 * (dz(1) + dy(2))];
        test_pop[id] = lift_d3q19_hermite(rhos[id], vel[id], s0, tau, lift_neq);
    } } }
    let mut max_echo = 0.0_f64;
    for _ in 0..steps {
        bgk_collide_stream_3d(&mut ref_pop, &mut scratch, n, tau);
        bgk_collide_stream_3d(&mut test_pop, &mut scratch, n, tau);
        let l2: f64 = ref_pop.iter().zip(&test_pop).map(|(a, b)| (a.iter().sum::<f64>() - b.iter().sum::<f64>()).powi(2)).sum();
        max_echo = max_echo.max((l2 / (n * n * n) as f64).sqrt());
    }
    max_echo
}
