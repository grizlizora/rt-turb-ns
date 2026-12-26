//! #10: Cell-centered 13D multivector extractor Cl(3,0,1) + Sym_0^2
//! averaging staggered edge 1-cochains to cell centers with exact DEC divergence B1 * star1 * u.

use crate::dec_topology::PeriodicDecComplex;
use crate::HodgeDiag;

/// 13D multivector at a cell: u(3) + omega(3) + helicity(1) + Sym_0^2 strain(5) + div(1).
#[derive(Debug, Clone, Copy, Default)]
pub struct Multivector13D {
    pub u: [f64; 3],
    pub omega: [f64; 3],
    pub helicity: f64,
    pub strain_sym0: [f64; 5],
    pub grad_u: [[f64; 3]; 3],
    pub div_u: f64,
}

impl Multivector13D {
    /// Extract cell-centered 13D multivector via staggered edge averaging and exact DEC divergence.
    pub fn extract(dec: &PeriodicDecComplex, star1: &HodgeDiag, u: &[f64], i: usize, j: usize, k: usize) -> Self {
        let (nx, ny, nz) = (dec.grid.nx, dec.grid.ny, dec.grid.nz);
        let (hx, hy, hz) = (dec.grid.hx(), dec.grid.hy(), dec.grid.hz());
        let vol = hx * hy * hz;
        // Cell-centered physical velocity by averaging opposite staggered edges
        let vx = |x, y, z| 0.5 * (u[dec.eid(0, x, y, z)] + u[dec.eid(0, x + nx - 1, y, z)]) / hx;
        let vy = |x, y, z| 0.5 * (u[dec.eid(1, x, y, z)] + u[dec.eid(1, x, y + ny - 1, z)]) / hy;
        let vz = |x, y, z| 0.5 * (u[dec.eid(2, x, y, z)] + u[dec.eid(2, x, y, z + nz - 1)]) / hz;
        let (ux, uy, uz) = (vx(i, j, k), vy(i, j, k), vz(i, j, k));
        let dux_dx = (u[dec.eid(0, i, j, k)] - u[dec.eid(0, i + nx - 1, j, k)]) / (hx * hx);
        let duy_dy = (u[dec.eid(1, i, j, k)] - u[dec.eid(1, i, j + ny - 1, k)]) / (hy * hy);
        let duz_dz = (u[dec.eid(2, i, j, k)] - u[dec.eid(2, i, j, k + nz - 1)]) / (hz * hz);
        let dux_dy = (vx(i, j + 1, k) - vx(i, j + ny - 1, k)) / (2.0 * hy);
        let duy_dx = (vy(i + 1, j, k) - vy(i + nx - 1, j, k)) / (2.0 * hx);
        let dux_dz = (vx(i, j, k + 1) - vx(i, j, k + nz - 1)) / (2.0 * hz);
        let duz_dx = (vz(i + 1, j, k) - vz(i + nx - 1, j, k)) / (2.0 * hx);
        let duy_dz = (vy(i, j, k + 1) - vy(i, j, k + nz - 1)) / (2.0 * hz);
        let duz_dy = (vz(i, j + 1, k) - vz(i, j + ny - 1, k)) / (2.0 * hy);
        // Exact DEC divergence (B1 * star1 * u)_v / V_cell
        let (ex_p, ex_m) = (dec.eid(0, i, j, k), dec.eid(0, i + nx - 1, j, k));
        let (ey_p, ey_m) = (dec.eid(1, i, j, k), dec.eid(1, i, j + ny - 1, k));
        let (ez_p, ez_m) = (dec.eid(2, i, j, k), dec.eid(2, i, j, k + nz - 1));
        let div_u = ((star1[ex_p] * u[ex_p] - star1[ex_m] * u[ex_m])
            + (star1[ey_p] * u[ey_p] - star1[ey_m] * u[ey_m])
            + (star1[ez_p] * u[ez_p] - star1[ez_m] * u[ez_m])) / vol;
        let omega = [duz_dy - duy_dz, dux_dz - duz_dx, duy_dx - dux_dy];
        let tr3 = (dux_dx + duy_dy + duz_dz) / 3.0;
        Self {
            u: [ux, uy, uz],
            omega,
            helicity: ux * omega[0] + uy * omega[1] + uz * omega[2],
            strain_sym0: [
                dux_dx - tr3, duy_dy - tr3,
                0.5 * (dux_dy + duy_dx), 0.5 * (dux_dz + duz_dx), 0.5 * (duy_dz + duz_dy),
            ],
            grad_u: [[dux_dx, dux_dy, dux_dz], [duy_dx, duy_dy, duy_dz], [duz_dx, duz_dy, duz_dz]],
            div_u,
        }
    }
}
