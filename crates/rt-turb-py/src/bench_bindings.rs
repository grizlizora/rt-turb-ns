//! PyO3 STL inspection and Regime 5B anisotropic wall SA-AMG vs CG benchmark bindings.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rt_turb_core::io_vtk_zarr::parse_stl_auto;
use rt_turb_core::GridShape;

#[pyfunction]
pub(crate) fn inspect_binary_stl(bytes: &[u8]) -> PyResult<(usize, [f32; 3], [f32; 3])> {
    let mesh = parse_stl_auto(bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((mesh.triangles.len(), mesh.bmin, mesh.bmax))
}

#[pyfunction]
pub(crate) fn inspect_stl(bytes: &[u8]) -> PyResult<(usize, [f32; 3], [f32; 3])> {
    inspect_binary_stl(bytes)
}

/// Regime 5B benchmark: Anisotropic stretched wall (A=100) SA-AMG V-cycle vs unpreconditioned CG.
#[pyfunction]
pub(crate) fn benchmark_aniso_wall_amg_vs_cg(py: Python<'_>, n: usize) -> PyResult<Py<PyDict>> {
    let (amg_it, amg_setup_ms, amg_solve_ms, amg_rel, cg_it, cg_ms, cg_rel) = py.allow_threads(|| {
        let g = GridShape::new(n, n, n, 100.0, 10.0, 1.0);
        let w = [1.0, 100.0, 10_000.0];
        let lap = rt_turb_core::qec_dipole::assemble_aniso_laplacian(g, w);
        let csr = lap.to_csr();
        let ts = std::time::Instant::now();
        let amg = rt_turb_core::semi_coarsening_amg::SemiCoarseningAmg::build_structured(g, w, 8);
        let mut amg_ws = amg.make_workspace();
        let amg_setup_ms = ts.elapsed().as_secs_f64() * 1000.0;
        let rhs: Vec<f64> = (0..g.num_vertices()).map(|i| ((i as f64) * 0.37).sin()).collect();
        let t0 = std::time::Instant::now();
        let (_, amg_it, amg_rel) = amg.solve_pcg_ws(&rhs, None, 1e-8, 40, &mut amg_ws);
        let amg_solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        let mean = rhs.iter().sum::<f64>() / rhs.len() as f64;
        let b0: Vec<f64> = rhs.iter().map(|v| v - mean).collect();
        let bn = b0.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        let (mut x, mut r, mut p) = (vec![0.0; b0.len()], b0.clone(), b0);
        let mut rr: f64 = r.iter().map(|v| v * v).sum();
        let mut cg_it = 0usize;
        for it in 0..400 {
            cg_it = it;
            if rr.sqrt() / bn <= 1e-8 { break; }
            let ap = csr.matvec(&p);
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap <= 1e-30 { break; }
            let al = rr / pap;
            for i in 0..x.len() { x[i] += al * p[i]; r[i] -= al * ap[i]; }
            let rr_n: f64 = r.iter().map(|v| v * v).sum();
            let bt = rr_n / rr.max(1e-30);
            for i in 0..p.len() { p[i] = r[i] + bt * p[i]; }
            rr = rr_n;
        }
        (amg_it, amg_setup_ms, amg_solve_ms, amg_rel, cg_it, t1.elapsed().as_secs_f64() * 1000.0, rr.sqrt() / bn)
    });
    let d = PyDict::new(py);
    d.set_item("n", n)?; d.set_item("amg_iters", amg_it)?;
    d.set_item("amg_setup_ms", amg_setup_ms)?; d.set_item("amg_solve_ms", amg_solve_ms)?;
    d.set_item("amg_ms", amg_solve_ms)?; d.set_item("amg_rel", amg_rel)?;
    d.set_item("cg_iters", cg_it)?; d.set_item("cg_ms", cg_ms)?; d.set_item("cg_rel", cg_rel)?;
    Ok(d.unbind())
}
