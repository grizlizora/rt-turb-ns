//! 3D-MERA disentangler building blocks: Remez-3 Polar-Express (zero SVD), Spin(3) frame alignment,
//! and zero-copy `Cow` Lagrangian periodic de-sweeping.

use crate::dec_topology::PeriodicDecComplex;
use std::borrow::Cow;

pub fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 { for j in 0..3 { c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum(); } }
    c
}

pub fn mat3_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]
}

/// Zero-SVD 5th-order Remez-3 Polar-Express orthogonalization.
pub fn remez3_polar_ortho(mut x: [[f64; 3]; 3], max_iter: usize) -> [[f64; 3]; 3] {
    let frob = x.iter().flatten().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
    for row in &mut x { for v in row { *v /= frob; } }
    for _ in 0..max_iter {
        let g = mat3_mul(&mat3_transpose(&x), &x);
        let g2 = mat3_mul(&g, &g);
        let (mut poly, mut err) = ([[0.0; 3]; 3], 0.0_f64);
        for i in 0..3 {
            for j in 0..3 {
                let id = if i == j { 1.0 } else { 0.0 };
                err = err.max((g[i][j] - id).abs());
                poly[i][j] = 1.875 * id - 1.25 * g[i][j] + 0.375 * g2[i][j];
            }
        }
        x = mat3_mul(&x, &poly);
        if err < 1e-14 { break; }
    }
    x
}

/// Spin(3) quaternion frame rotation aligning local vorticity axis `omega` to e_z.
pub fn spin3_align_rotation(omega: [f64; 3]) -> [[f64; 3]; 3] {
    let norm = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
    if norm < 1e-14 { return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; }
    let (ox, oy, oz) = (omega[0] / norm, omega[1] / norm, omega[2] / norm);
    let (w, qx, qy, qz) = if oz > -0.999_999 {
        let s = (2.0 * (1.0 + oz)).sqrt(); (0.5 * s, oy / s, -ox / s, 0.0)
    } else { (0.0, 1.0, 0.0, 0.0) };
    [
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - w * qz), 2.0 * (qx * qz + w * qy)],
        [2.0 * (qx * qy + w * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - w * qx)],
        [2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ]
}

/// Genuine Lagrangian periodic de-sweeping U_sweep^{Lagr} returning zero-copy `Cow::Borrowed`
/// when mean advection shift is zero (eliminating redundant 3*N^3 copy on periodic TGV!).
pub fn lagrangian_desweep<'a>(dec: &PeriodicDecComplex, u: &'a [f64], dt: f64) -> Cow<'a, [f64]> {
    let (nx, ny, nz, nv) = (dec.grid.nx, dec.grid.ny, dec.grid.nz, dec.grid.num_vertices());
    let (hx, hy, hz) = (dec.grid.hx(), dec.grid.hy(), dec.grid.hz());
    let mean = [
        u[0..nv].iter().sum::<f64>() / (nv as f64 * hx),
        u[nv..(2 * nv)].iter().sum::<f64>() / (nv as f64 * hy),
        u[(2 * nv)..(3 * nv)].iter().sum::<f64>() / (nv as f64 * hz),
    ];
    let shift = [-mean[0] * dt / hx, -mean[1] * dt / hy, -mean[2] * dt / hz];
    if shift[0].abs() + shift[1].abs() + shift[2].abs() < 1e-14 { return Cow::Borrowed(u); }
    let mut out = vec![0.0; 3 * nv];
    for a in 0..3 {
        for i in 0..nx { for j in 0..ny { for k in 0..nz {
            let (fx, fy, fz) = (i as f64 + shift[0], j as f64 + shift[1], k as f64 + shift[2]);
            let (ix, iy, iz) = (fx.floor() as isize, fy.floor() as isize, fz.floor() as isize);
            let (tx, ty, tz) = (fx - ix as f64, fy - iy as f64, fz - iz as f64);
            let mut val = 0.0;
            for dx in 0..2 { for dy in 0..2 { for dz in 0..2 {
                let (wx, wy, wz) = (if dx == 0 { 1.0 - tx } else { tx }, if dy == 0 { 1.0 - ty } else { ty }, if dz == 0 { 1.0 - tz } else { tz });
                let (gi, gj, gk) = ((ix + dx).rem_euclid(nx as isize) as usize, (iy + dy).rem_euclid(ny as isize) as usize, (iz + dz).rem_euclid(nz as isize) as usize);
                val += wx * wy * wz * u[dec.eid(a, gi, gj, gk)];
            } } }
            out[dec.eid(a, i, j, k)] = val;
        } } }
    }
    Cow::Owned(out)
}
