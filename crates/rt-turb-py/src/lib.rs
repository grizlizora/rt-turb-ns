//! PyO3 native extension module `rt_turb_ns._core` with true zero-copy Python Buffer Protocol.

mod bench_bindings;
mod oracles_w12;
mod oracles_w3;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rt_turb_core::closure_params::ClosureParams;
use rt_turb_core::io_vtk_zarr::{
    encode_arrow_flight_frame_header, write_vtk_vti_full, write_zarr_v3_velocity_4d,
};
use rt_turb_core::macro_step::RtTurbEngine;
use rt_turb_core::{GridShape, SimConfig};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

#[pyclass]
pub struct RtTurbSolver {
    engine: RtTurbEngine,
    shape: [ffi::Py_ssize_t; 4],
    strides: [ffi::Py_ssize_t; 4],
}

#[pymethods]
impl RtTurbSolver {
    #[new]
    #[pyo3(signature = (nx=4, ny=4, nz=4, reynolds=1600.0, seed=42, lx=None, ly=None, lz=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nx: usize, ny: usize, nz: usize, reynolds: f64, seed: u64,
        lx: Option<f64>, ly: Option<f64>, lz: Option<f64>,
    ) -> PyResult<Self> {
        let tau = std::f64::consts::TAU;
        let (lx_v, ly_v, lz_v) = (lx.unwrap_or(tau), ly.unwrap_or(tau), lz.unwrap_or(tau));
        if nx < 2 || ny < 2 || nz < 2 || !reynolds.is_finite() || reynolds <= 0.0
            || !lx_v.is_finite() || !ly_v.is_finite() || !lz_v.is_finite() || lx_v <= 0.0 || ly_v <= 0.0 || lz_v <= 0.0
        {
            return Err(pyo3::exceptions::PyValueError::new_err("Invalid grid (nx,ny,nz>=2), box lengths (>0), or reynolds (>0)"));
        }
        let grid = GridShape::new(nx, ny, nz, lx_v, ly_v, lz_v);
        let item = std::mem::size_of::<f64>() as ffi::Py_ssize_t;
        let (nxi, nyi, nzi) = (nx as ffi::Py_ssize_t, ny as ffi::Py_ssize_t, nz as ffi::Py_ssize_t);
        Ok(Self {
            engine: RtTurbEngine::new_tgv(SimConfig::new(grid, reynolds, seed)),
            shape: [3, nxi, nyi, nzi], strides: [nxi * nyi * nzi * item, nyi * nzi * item, nzi * item, item],
        })
    }

    #[pyo3(signature = (dt=None))]
    pub fn step_macro(&mut self, py: Python<'_>, dt: Option<f64>) -> PyResult<Py<PyDict>> {
        if let Some(d) = dt {
            if !d.is_finite() || d <= 0.0 { return Err(pyo3::exceptions::PyValueError::new_err("dt must be finite and > 0")); }
        }
        let r = py.allow_threads(|| self.engine.step_macro_with_dt(dt));
        let d = PyDict::new(py);
        d.set_item("step", r.step)?; d.set_item("dt", r.dt)?; d.set_item("lts_level", r.lts_level)?;
        d.set_item("energy", r.energy)?; d.set_item("helicity", r.helicity)?; d.set_item("enstrophy", r.enstrophy)?;
        d.set_item("div_inf", r.div_inf)?; d.set_item("alpha", r.alpha)?; d.set_item("g_cusp", r.g_cusp)?;
        d.set_item("e_sgs", r.e_sgs)?; d.set_item("s_th", r.s_th)?; d.set_item("k_c", r.k_c)?;
        d.set_item("mode_dense", r.mode_dense)?; d.set_item("bernstein_min", r.bernstein_min)?;
        d.set_item("momentum_drift_i128", r.momentum_drift_i128 as i64)?;
        d.set_item("wall_tau", r.wall_tau)?; d.set_item("f_coh", r.f_coh)?; d.set_item("lbm_neq_norm", r.lbm_neq_norm)?;
        d.set_item("obstacle_force", r.obstacle_force.to_vec())?;
        Ok(d.unbind())
    }

    /// Load an external 3D physical velocity field (flattened `(3, Nx, Ny, Nz)`) in-place & project div-free.
    pub fn set_velocity_field(&mut self, u_phys: Vec<f64>) -> PyResult<()> {
        let expected = self.engine.cfg.grid.num_edges();
        if u_phys.len() != expected || !u_phys.iter().all(|v| v.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("Expected {expected} finite entries, got len {}", u_phys.len())));
        }
        self.engine.set_velocity_field(&u_phys);
        Ok(())
    }

    /// Register STL immersed-boundary Brinkman penalization mask from `(bmin, bmax)`.
    pub fn set_obstacle_aabb(&mut self, bmin: [f64; 3], bmax: [f64; 3]) -> usize {
        self.engine.set_obstacle_aabb(bmin, bmax)
    }

    pub fn set_closure_params(&mut self, params: [f64; 8]) {
        self.engine.set_closure_params(ClosureParams::from_array(params));
    }

    pub fn closure_params(&self) -> [f64; 8] { self.engine.closure_params.to_array() }

    /// Raw heap pointer of Rust `engine.u` for zero-copy identity verification.
    pub fn velocity_data_ptr(&self) -> usize { self.engine.u.as_ptr() as usize }

    /// Zero-copy PEP 3118 Python buffer protocol (`np.asarray(solver)` shares Rust memory directly!).
    unsafe fn __getbuffer__(slf: PyRef<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let item = std::mem::size_of::<f64>() as ffi::Py_ssize_t;
        (*view).buf = slf.engine.u.as_ptr() as *mut c_void;
        (*view).len = (slf.engine.u.len() as ffi::Py_ssize_t) * item;
        (*view).readonly = 0;
        (*view).itemsize = item;
        (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 { c"d".as_ptr() as *mut c_char } else { std::ptr::null_mut() };
        (*view).ndim = 4;
        (*view).shape = slf.shape.as_ptr() as *mut ffi::Py_ssize_t;
        (*view).strides = slf.strides.as_ptr() as *mut ffi::Py_ssize_t;
        (*view).suboffsets = std::ptr::null_mut();
        (*view).internal = std::ptr::null_mut();
        (*view).obj = slf.as_ptr();
        ffi::Py_INCREF((*view).obj);
        Ok(())
    }

    pub fn grid_shape(&self) -> (usize, usize, usize) { (self.engine.cfg.grid.nx, self.engine.cfg.grid.ny, self.engine.cfg.grid.nz) }
    #[getter] pub fn solver_engine(&self) -> &'static str { "rust-cpu-fp64" }
    #[getter] pub fn dtype_label(&self) -> &'static str { "fp64" }
    #[getter] pub fn device(&self) -> &'static str { "cpu" }
    pub fn peak_vram_mb(&self) -> f64 { 0.0 }
    pub fn rust_heap_bytes(&self) -> usize { self.engine.heap_bytes() }
    pub fn pressure_field(&self) -> Vec<f64> { self.engine.pressure.clone() }
    pub fn vorticity_field(&self) -> Vec<f64> { self.engine.vorticity_field() }
    pub fn physical_velocity(&self) -> Vec<f64> { self.engine.physical_velocity() }
    pub fn frame_header_bytes(&self) -> Vec<u8> { encode_arrow_flight_frame_header(self.engine.step_idx, self.engine.cfg.grid, 3).to_vec() }

    pub fn export_vtk(&self, path: &str) -> PyResult<()> {
        let nv = self.engine.cfg.grid.num_vertices();
        let (u_phys, vort) = (self.engine.physical_velocity(), self.engine.vorticity_field());
        let vm: Vec<f64> = (0..nv).map(|v| (vort[v].powi(2) + vort[nv + v].powi(2) + vort[2 * nv + v].powi(2)).sqrt()).collect();
        write_vtk_vti_full(Path::new(path), self.engine.cfg.grid, &u_phys, &self.engine.pressure, &vm)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
    pub fn export_zarr(&self, dir: &str) -> PyResult<()> {
        write_zarr_v3_velocity_4d(Path::new(dir), self.engine.cfg.grid, &self.engine.physical_velocity())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    rt_turb_core::init_pcore_rayon_pool();
    m.add_class::<RtTurbSolver>()?;
    m.add_function(wrap_pyfunction!(bench_bindings::inspect_binary_stl, m)?)?;
    m.add_function(wrap_pyfunction!(bench_bindings::inspect_stl, m)?)?;
    m.add_function(wrap_pyfunction!(bench_bindings::benchmark_aniso_wall_amg_vs_cg, m)?)?;
    m.add_function(wrap_pyfunction!(oracles_w12::run_oracle_o1_o3, m)?)?;
    m.add_function(wrap_pyfunction!(oracles_w12::run_oracle_o4_o7, m)?)?;
    m.add_function(wrap_pyfunction!(oracles_w3::run_oracle_o8_o10, m)?)?;
    Ok(())
}
