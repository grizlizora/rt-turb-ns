//! Live acyclic 6-step macro-step pipeline wiring all RT-TURB-NS stages:
//! 4-color L2-roofline workspace (<=115 B/DOF), zero-extra-RAM R2C Spectral-DEC, Symanzik-4
//! Lamb-Cayley/ASPC/AA(3), fused diagnostics, 3D active-brick Sparse LTS, 1-loop FRG, & ChaosFilter.

use crate::bernstein_metric::TrilinearBrickMap;
use crate::brick_tree::{brick_size_for_grid, BrickTree};
use crate::chaos_band_filter::ChaosBandFilter;
use crate::closure_params::ClosureParams;
use crate::engine_boundary::{
    add_div_free_curl_mem_force, apply_brinkman_penalization, build_obstacle_edge_mask,
    build_tgv_edges, physical_to_edge_cochain, quantize_mom_sum_i128,
};
use crate::fuel_meter::{BumplessField, ExecutionMode, FuelMeter};
use crate::generic_closure::{frenet_serret_mask, GenericClosureState};
use crate::lamb_cayley::{LambCayleyCore, LambWorkspace};
use crate::macro_step_state::{collect_obstacle_bricks, extract_physical_velocity, extract_vorticity_field, finalize_diagnostics_and_calib};
use crate::multirate_reflux::schedule_lts_level;
use crate::multivector_13d::Multivector13D;
use crate::online_calib::OnlineCalibrator;
use crate::qec_dipole::qec_dual_moat_local_bricks;
use crate::sparse_lts::{compute_brick_metrics, SparseBrickReflux3D};
use crate::wall_lifting::{ep3_nonnormality, OustaloupHalfDerivative};
use crate::{max_abs_finite, SimConfig};

pub use crate::macro_step_state::{CachedDiag, MacroStepReport};

pub struct RtTurbEngine {
    pub cfg: SimConfig, pub core: LambCayleyCore, pub u: Vec<f64>, pub pressure: Vec<f64>,
    pub ws: LambWorkspace, pub closure: GenericClosureState, pub calib: OnlineCalibrator,
    pub wall_op: OustaloupHalfDerivative, pub fuel: FuelMeter, pub bumpless: BumplessField,
    pub brick_tree: BrickTree, pub sparse_lts: SparseBrickReflux3D, pub brick_map: TrilinearBrickMap,
    pub chaos_filter: ChaosBandFilter, pub obstacle_mask: Vec<bool>, pub obstacle_bricks: Vec<usize>,
    pub closure_params: ClosureParams, pub last_diag: Option<CachedDiag>, pub step_idx: u64,
}

impl RtTurbEngine {
    pub fn new_tgv(cfg: SimConfig) -> Self {
        let core = LambCayleyCore::new_spectral_fast(cfg.grid);
        let mut ws = LambWorkspace::new_for_grid(cfg.grid);
        let mut u = vec![0.0; cfg.grid.num_edges()];
        let raw_tgv = build_tgv_edges(&core.dec);
        core.project_div_free_into(&raw_tgv, &mut u, &mut ws, 1e-14);
        let bs = brick_size_for_grid(cfg.grid);
        let (bx, by, bz) = ((cfg.grid.nx / bs).max(2), (cfg.grid.ny / bs).max(2), (cfg.grid.nz / bs).max(2));
        let n_b = bx * by * bz;
        Self {
            ws, cfg, core, u, pressure: vec![0.0; cfg.grid.num_vertices()],
            bumpless: BumplessField::new_lazy(cfg.grid.num_edges(), [0.0; 3], 1e-5),
            closure: GenericClosureState::new(1e-5, &[1e-3, 1e-1, 1.0], cfg.seed),
            calib: OnlineCalibrator::new(1.5), wall_op: OustaloupHalfDerivative::new(1e-2, 1e2, 11),
            fuel: FuelMeter::new(ExecutionMode::Sparse),
            brick_tree: BrickTree::new(bx, by, bz, vec![[0, 0, 0]; n_b]),
            sparse_lts: SparseBrickReflux3D::new(n_b, cfg.grid.num_vertices()),
            brick_map: TrilinearBrickMap::axis_aligned(cfg.grid.hx(), cfg.grid.hy(), cfg.grid.hz()),
            chaos_filter: ChaosBandFilter::new(cfg.grid.num_edges()),
            obstacle_mask: Vec::new(), obstacle_bricks: Vec::new(), closure_params: ClosureParams::default(),
            last_diag: None, step_idx: 0,
        }
    }

    pub fn set_closure_params(&mut self, p: ClosureParams) { self.closure_params = p.clamp_valid(); self.calib.theta[0] = self.closure_params.theta_0; }
    pub fn physical_velocity(&self) -> Vec<f64> { extract_physical_velocity(self.cfg.grid, &self.u) }
    pub fn vorticity_field(&self) -> Vec<f64> { extract_vorticity_field(self.cfg.grid, &self.u) }

    pub fn heap_bytes(&self) -> usize {
        (self.u.capacity() + self.pressure.capacity()) * 8
            + self.obstacle_mask.capacity() + self.obstacle_bricks.capacity() * 8
            + self.core.heap_bytes() + self.ws.heap_bytes() + self.brick_tree.heap_bytes()
            + self.sparse_lts.heap_bytes() + self.bumpless.heap_bytes() + self.chaos_filter.heap_bytes()
    }

    pub fn set_velocity_field(&mut self, u_phys: &[f64]) {
        let edges = physical_to_edge_cochain(self.cfg.grid, u_phys);
        self.core.project_div_free_into(&edges, &mut self.u, &mut self.ws, 1e-14); self.last_diag = None;
    }
    pub fn set_obstacle_aabb(&mut self, bmin: [f64; 3], bmax: [f64; 3]) -> usize {
        self.obstacle_mask = build_obstacle_edge_mask(&self.core.dec, bmin, bmax);
        collect_obstacle_bricks(&self.brick_tree, self.cfg.grid, &self.obstacle_mask, &mut self.obstacle_bricks);
        self.last_diag = None; self.obstacle_mask.iter().filter(|&&s| s).count()
    }

    pub fn step_macro_with_dt(&mut self, dt_override: Option<f64>) -> MacroStepReport {
        let (g, nv) = (self.cfg.grid, self.cfg.grid.num_vertices());
        let (hs, vol) = ([g.hx(), g.hy(), g.hz()], g.lx * g.ly * g.lz);
        let h_min = hs[0].min(hs[1]).min(hs[2]);
        let u_max = (0..3).map(|a| max_abs_finite(&self.u[a * nv..(a + 1) * nv]) / hs[a]).fold(0.0_f64, |m, v| if m.is_finite() && v.is_finite() { m.max(v) } else { f64::NAN });
        assert!(u_max.is_finite(), "Velocity field contains non-finite values");
        let dt = match dt_override {
            Some(d) => { assert!(d.is_finite() && d > 0.0, "dt must be finite and > 0"); d }
            None => (self.cfg.cfl_target * h_min / (u_max + 0.5)).min(0.05),
        };
        let (inv0, (pi, pj, pk), _, mom_before) = match self.last_diag {
            Some(d) => d,
            None => { let (iv, pk_v, fc, ms) = self.core.invariants_and_diag_ws(&self.u, &mut self.ws); (iv, pk_v, fc, quantize_mom_sum_i128(ms)) }
        };
        let mv0 = Multivector13D::extract(&self.core.dec, &self.core.star1, &self.u, pi, pj, pk);
        let lts_level = schedule_lts_level(u_max / h_min, 0.5, ep3_nonnormality(mv0.grad_u) * u_max / h_min, dt, 2);
        let (mut use_sparse_lts, nb) = (false, self.brick_tree.num_bricks());
        if nb > 8 && lts_level >= 1 {
            let (stiff, flat, has_obs) = compute_brick_metrics(&self.brick_tree, g, &self.ws.s2, &self.obstacle_mask);
            self.brick_tree.schedule_brick_levels(&stiff, &flat, &has_obs, dt, lts_level);
            let active_cnt = self.brick_tree.t_levels.iter().filter(|&&l| l > 0).count();
            use_sparse_lts = active_cnt > 0 && (active_cnt as f64) < 0.45 * (nb as f64);
        }
        let substeps = if use_sparse_lts { 1usize } else { 1usize << lts_level.min(2) };
        let dt_sub = dt / substeps as f64;
        let re_delta = ((2.0 * inv0.energy / vol.max(1e-12)).sqrt() * h_min / self.cfg.viscosity().max(1e-12)).max(0.0);
        let eta_brink = dt_sub / (1.0 + re_delta).ln().max(1e-6);
        let live_gate = ((1.0 - self.calib.alpha).max(0.0) + inv0.helicity.abs() / (2.0 * (inv0.energy * inv0.enstrophy).sqrt() + 1e-18)).tanh();
        let wall_tau = self.wall_op.wall_shear_stress(u_max, dt, 1.0, self.cfg.viscosity());
        let (periodic_fsal, single_clean) = (self.obstacle_mask.is_empty() && substeps > 1, substeps == 1 && self.obstacle_mask.is_empty());
        let (mut qec_pairs, mut obstacle_force, inv_dt) = (0usize, [0.0; 3], 1.0 / dt);
        if !single_clean { self.pressure.fill(0.0); }
        for s in 0..substeps {
            let inv_m = if s == 0 { inv0 } else { self.core.invariants_ws(&self.u, &mut self.ws) };
            let chi_fs = frenet_serret_mask(inv_m.enstrophy.sqrt(), inv_m.helicity.abs());
            let c_scale = (2.0 - self.calib.alpha).clamp(0.5, 1.8) * (1.0 + self.calib.theta[0].abs());
            let eps_phys = 2.0 * self.cfg.viscosity() * inv_m.enstrophy * c_scale;
            let (nu_e, rho_abs, mf) = self.closure.step_closure(dt_sub, inv_m.enstrophy.max(1e-6), eps_phys, 0.05 * eps_phys, chi_fs, mv0.strain_sym0);
            let nu_eddy = self.closure_params.eddy_viscosity(h_min, inv_m.enstrophy, vol, chi_fs, c_scale);
            let nu_tot = self.closure_params.total_viscosity(self.cfg.viscosity(), nu_e, nu_eddy, self.calib.g_cusp, self.calib.g_casc, h_min, dt_sub);
            if !(periodic_fsal && s > 0) { self.core.apply_viscous_diffusion_into_s0(&self.u, 0.5 * dt_sub, nu_tot, &mut self.ws); std::mem::swap(&mut self.u, &mut self.ws.s0); }
            self.core.step_inviscid_cayley_into_s0(&self.u, dt_sub, live_gate, 6, &mut self.ws);
            if single_clean { self.pressure.copy_from_slice(&self.ws.rhs); }
            else { let w_sub = 1.0 / substeps as f64; for (p, &phi_v) in self.pressure.iter_mut().zip(&self.ws.rhs) { *p += phi_v * w_sub; } }
            let dt_visc2 = if periodic_fsal && s + 1 < substeps { dt_sub } else { 0.5 * dt_sub };
            self.core.apply_viscous_diffusion_from_s0(&mut self.u, dt_visc2, nu_tot, &mut self.ws);
            add_div_free_curl_mem_force(g, &self.core.star1, mf, self.closure_params.c_mem * dt_sub * rho_abs * self.calib.g_cusp, &mut self.u);
            if !self.obstacle_mask.is_empty() {
                let (_, f_sub) = apply_brinkman_penalization(&mut self.u, &self.core.star1, &self.obstacle_mask, dt_sub, eta_brink);
                for a in 0..3 { obstacle_force[a] += f_sub[a] / substeps as f64; }
                if !self.obstacle_bricks.is_empty() { qec_pairs += qec_dual_moat_local_bricks(&self.brick_tree, g, &self.obstacle_bricks, &mut self.u, &self.core.star1, &mut self.sparse_lts.qec_ws); }
                std::mem::swap(&mut self.u, &mut self.ws.s0);
                self.core.project_div_free_from_s0(&mut self.u, &mut self.ws, 1e-14);
                for (p, &phi_v) in self.pressure.iter_mut().zip(&self.ws.rhs) { *p += phi_v * inv_dt; }
            }
        }
        if use_sparse_lts {
            self.sparse_lts.dispatch_active_slabs(&self.brick_tree, g, &mut self.u, &self.core.star1, dt);
            std::mem::swap(&mut self.u, &mut self.ws.s0);
            self.core.project_div_free_from_s0(&mut self.u, &mut self.ws, 1e-14);
        }
        finalize_diagnostics_and_calib(self, dt, lts_level, mom_before, re_delta, wall_tau, qec_pairs, obstacle_force)
    }

    pub fn step_macro(&mut self) -> MacroStepReport { self.step_macro_with_dt(None) }
}
