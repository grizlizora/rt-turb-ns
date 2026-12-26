//! Deterministic small dense linear algebra (3x3 inverse, Jacobi symmetric eigensolver).

/// Invert a 3x3 matrix and return (det, inverse).
pub fn invert_3x3(j: [[f64; 3]; 3]) -> (f64, [[f64; 3]; 3]) {
    let c00 = j[1][1] * j[2][2] - j[1][2] * j[2][1];
    let c01 = -(j[1][0] * j[2][2] - j[1][2] * j[2][0]);
    let c02 = j[1][0] * j[2][1] - j[1][1] * j[2][0];
    let c10 = -(j[0][1] * j[2][2] - j[0][2] * j[2][1]);
    let c11 = j[0][0] * j[2][2] - j[0][2] * j[2][0];
    let c12 = -(j[0][0] * j[2][1] - j[0][1] * j[2][0]);
    let c20 = j[0][1] * j[1][2] - j[0][2] * j[1][1];
    let c21 = -(j[0][0] * j[1][2] - j[0][2] * j[1][0]);
    let c22 = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    let det = j[0][0] * c00 + j[0][1] * c01 + j[0][2] * c02;
    let inv_d = 1.0 / det;
    let inv = [
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ];
    (det, inv)
}

#[inline]
pub fn mat3_t_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Exact Jacobi symmetric eigendecomposition returning (sorted_eigenvalues, column_eigenvectors).
pub fn symmetric_eigen_full(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    for _ in 0..(50 * n * n) {
        let (mut p, mut q, mut max_off) = (0usize, 1usize, 0.0_f64);
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
                if val > max_off { max_off = val; p = i; q = j; }
            }
        }
        if max_off < 1e-14 { break; }
        let (app, aqq, apq) = (a[p * n + p], a[q * n + q], a[p * n + q]);
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) }
                else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for k in 0..n {
            if k != p && k != q {
                let (akp, akq) = (a[k * n + p], a[k * n + q]);
                let (np, nq) = (c * akp - s * akq, s * akp + c * akq);
                a[k * n + p] = np; a[p * n + k] = np;
                a[k * n + q] = nq; a[q * n + k] = nq;
            }
            let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
            v[k * n + p] = c * vkp - s * vkq;
            v[k * n + q] = s * vkp + c * vkq;
        }
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0; a[q * n + p] = 0.0;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let eigs: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut v_sorted = vec![0.0; n * n];
    for (col_new, &col_old) in order.iter().enumerate() {
        for r in 0..n { v_sorted[r * n + col_new] = v[r * n + col_old]; }
    }
    (eigs, v_sorted)
}

/// Diagonal-scaled condition number kappa_2(D * M * D) with D_ii = M_ii^{-1/2}.
pub fn diag_scaled_condition_number(mat: &[f64], n: usize) -> (f64, f64, f64) {
    let inv_sqrt: Vec<f64> = (0..n).map(|i| 1.0 / mat[i * n + i].sqrt()).collect();
    let mut scaled = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n { scaled[i * n + j] = inv_sqrt[i] * mat[i * n + j] * inv_sqrt[j]; }
    }
    let (eigs, _) = symmetric_eigen_full(scaled, n);
    (eigs[0], eigs[n - 1], eigs[n - 1] / eigs[0])
}
