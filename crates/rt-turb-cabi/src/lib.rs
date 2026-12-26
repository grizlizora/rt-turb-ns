//! Zero-copy null-safe C ABI (`librt_turb`) for C/C++/Fortran/Julia/preCICE/Catalyst 2.

#[cfg(test)]
mod cabi_tests;

use rt_turb_core::io_vtk_zarr::write_vtk_vti_full;
use rt_turb_core::macro_step::{MacroStepReport, RtTurbEngine};
use rt_turb_core::{GridShape, SimConfig};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::path::Path;

#[repr(C)]
pub struct RtTurbHandle {
    engine: RtTurbEngine,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RtTurbStepMetrics {
    pub step: u64, pub dt: f64, pub energy: f64, pub helicity: f64,
    pub enstrophy: f64, pub div_inf: f64, pub alpha: f64, pub g_cusp: f64,
    pub e_sgs: f64, pub s_th: f64, pub bernstein_min: f64, pub wall_tau: f64,
    pub obstacle_force: [f64; 3], pub momentum_drift_low: i64,
    pub lts_level: u8, pub mode_dense: u8,
}

fn to_c_metrics(rep: MacroStepReport) -> RtTurbStepMetrics {
    RtTurbStepMetrics {
        step: rep.step, dt: rep.dt, energy: rep.energy, helicity: rep.helicity,
        enstrophy: rep.enstrophy, div_inf: rep.div_inf, alpha: rep.alpha, g_cusp: rep.g_cusp,
        e_sgs: rep.e_sgs, s_th: rep.s_th, bernstein_min: rep.bernstein_min, wall_tau: rep.wall_tau,
        obstacle_force: rep.obstacle_force, momentum_drift_low: rep.momentum_drift_i128 as i64,
        lts_level: rep.lts_level, mode_dense: u8::from(rep.mode_dense),
    }
}

#[no_mangle]
pub extern "C" fn rt_turb_create_box(
    nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64, reynolds: f64, seed: u64,
) -> *mut RtTurbHandle {
    if nx < 2 || ny < 2 || nz < 2
        || !lx.is_finite() || !ly.is_finite() || !lz.is_finite() || lx <= 0.0 || ly <= 0.0 || lz <= 0.0
        || !reynolds.is_finite() || reynolds <= 0.0
    {
        return std::ptr::null_mut();
    }
    let grid = GridShape::new(nx, ny, nz, lx, ly, lz);
    let cfg = SimConfig::new(grid, reynolds, seed);
    Box::into_raw(Box::new(RtTurbHandle { engine: RtTurbEngine::new_tgv(cfg) }))
}

#[no_mangle]
pub extern "C" fn rt_turb_create(
    nx: usize, ny: usize, nz: usize, reynolds: f64, seed: u64,
) -> *mut RtTurbHandle {
    let t = std::f64::consts::TAU;
    rt_turb_create_box(nx, ny, nz, t, t, t, reynolds, seed)
}

/// # Safety
/// `handle` and `out_metrics` must be valid aligned non-null pointers (or null for `-1`).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_step(handle: *mut RtTurbHandle, out_metrics: *mut RtTurbStepMetrics) -> c_int {
    if handle.is_null() || out_metrics.is_null() { return -1; }
    *out_metrics = to_c_metrics((*handle).engine.step_macro());
    0
}

/// # Safety
/// `handle` and `out_metrics` must be valid aligned non-null pointers and `dt > 0` finite.
#[no_mangle]
pub unsafe extern "C" fn rt_turb_step_dt(
    handle: *mut RtTurbHandle, dt: f64, out_metrics: *mut RtTurbStepMetrics,
) -> c_int {
    if handle.is_null() || out_metrics.is_null() { return -1; }
    if !dt.is_finite() || dt <= 0.0 { return -2; }
    *out_metrics = to_c_metrics((*handle).engine.step_macro_with_dt(Some(dt)));
    0
}

/// # Safety
/// `handle`, `bmin`, and `bmax` must be valid non-null pointers (`out_edges` optional).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_set_obstacle_aabb(
    handle: *mut RtTurbHandle, bmin: *const f64, bmax: *const f64, out_edges: *mut usize,
) -> c_int {
    if handle.is_null() || bmin.is_null() || bmax.is_null() { return -1; }
    let lo = [*bmin, *bmin.add(1), *bmin.add(2)];
    let hi = [*bmax, *bmax.add(1), *bmax.add(2)];
    let n = (*handle).engine.set_obstacle_aabb(lo, hi);
    if !out_edges.is_null() { *out_edges = n; }
    0
}

/// # Safety
/// `handle` must be a valid pointer returned by `rt_turb_create*` (or null).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_velocity_ptr(handle: *const RtTurbHandle) -> *const f64 {
    if handle.is_null() { std::ptr::null() } else { (*handle).engine.u.as_ptr() }
}

/// # Safety
/// `handle` must be a valid pointer returned by `rt_turb_create*` (or null).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_velocity_len(handle: *const RtTurbHandle) -> usize {
    if handle.is_null() { 0 } else { (*handle).engine.u.len() }
}

/// # Safety
/// `handle` must be a valid pointer returned by `rt_turb_create*` (or null).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_pressure_ptr(handle: *const RtTurbHandle) -> *const f64 {
    if handle.is_null() { std::ptr::null() } else { (*handle).engine.pressure.as_ptr() }
}

/// # Safety
/// `handle` must be a valid pointer returned by `rt_turb_create*` (or null).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_pressure_len(handle: *const RtTurbHandle) -> usize {
    if handle.is_null() { 0 } else { (*handle).engine.pressure.len() }
}

/// # Safety
/// `handle` must be valid and `path` a valid null-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn rt_turb_write_vti(handle: *const RtTurbHandle, path: *const c_char) -> c_int {
    if handle.is_null() || path.is_null() { return -1; }
    let Ok(p_str) = CStr::from_ptr(path).to_str() else { return -2; };
    let eng = &(*handle).engine;
    let nv = eng.cfg.grid.num_vertices();
    let (u_phys, vort) = (eng.physical_velocity(), eng.vorticity_field());
    let vort_mag: Vec<f64> = (0..nv)
        .map(|v| (vort[v].powi(2) + vort[nv + v].powi(2) + vort[2 * nv + v].powi(2)).sqrt())
        .collect();
    if write_vtk_vti_full(Path::new(p_str), eng.cfg.grid, &u_phys, &eng.pressure, &vort_mag).is_ok() { 0 } else { -3 }
}

/// # Safety
/// `handle` must be a pointer returned by `rt_turb_create*` (or null).
#[no_mangle]
pub unsafe extern "C" fn rt_turb_destroy(handle: *mut RtTurbHandle) {
    if !handle.is_null() { drop(Box::from_raw(handle)); }
}
