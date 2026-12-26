//! `rt-turb-core`: Deterministic native CPU core for RT-TURB-NS (12/12 closed-form puzzles).
//! Enforces strict typed contracts, zero magic constants, and deterministic seeds.

pub mod accel_subspace;
pub mod amg_cholesky;
pub mod amg_coarse;
pub mod amg_workspace;
pub mod bernstein_metric;
pub mod boundary_ops;
pub mod brick_tree;
pub mod calib_metrics;
pub mod chaos_band_filter;
pub mod chaos_metrics;
pub mod closure_params;
pub mod csr_mat;
pub mod dec_prolongation;
pub mod dec_topology;
pub mod engine_boundary;
pub mod fft_1d;
pub mod fft_real;
pub mod fuel_hysteresis;
pub mod fuel_meter;
pub mod generic_closure;
pub mod geom_amg;
pub mod geom_amg_coarse;
pub mod geom_amg_ops;
pub mod geom_amg_transfer;
pub mod io_vtk_zarr;
pub mod kbn_precision;
pub mod lamb_cayley;
pub mod lamb_kernels;
pub mod lamb_lift_pass;
pub mod lamb_workspace;
pub mod lbm_hermite;
pub mod linalg_small;
pub mod lts_queue;
pub mod macro_step;
pub mod macro_step_state;
pub mod matrix_free_curl;
pub mod matrix_free_dec;
pub mod matrix_free_stencils;
pub mod mera_disentangler;
pub mod mera_qtt_pdf;
pub mod multirate_reflux;
pub mod multivector_13d;
pub mod online_calib;
pub mod ozaki_crt;
pub mod pullback_hodge;
pub mod qec_dipole;
pub mod qec_global;
pub mod qtt_superleaf;
pub mod semi_coarsening_amg;
pub mod so3_gauge;
pub mod solver_accel;
pub mod sparse_lts;
pub mod sparse_mat;
pub mod spectral_dec;
pub mod spectral_fft_3d;
pub mod stencils_lifting;
pub mod stitching_gauge;
pub mod stl_ingest;
pub mod types;
pub mod wall_lifting;
pub mod zolotarev_chiral;

pub use types::{max_abs_finite, GridShape, HodgeDiag, SimConfig, SplitMix64};

/// Configure Rayon's default global pool to hardware P-cores on macOS Apple Silicon
/// (avoiding E-core straggler stalls when `RAYON_NUM_THREADS` is unset).
pub fn init_pcore_rayon_pool() {
    #[cfg(target_os = "macos")]
    {
        use std::os::raw::{c_char, c_int, c_void};
        if std::env::var_os("RAYON_NUM_THREADS").is_some() { return; }
        unsafe extern "C" {
            fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> c_int;
        }
        let (mut p_cores, mut len) = (0i32, std::mem::size_of::<i32>());
        let rc = unsafe { sysctlbyname(c"hw.perflevel0.physicalcpu".as_ptr(), (&mut p_cores as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
        if rc == 0 && p_cores >= 2 {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(p_cores as usize).build_global();
        }
    }
}
