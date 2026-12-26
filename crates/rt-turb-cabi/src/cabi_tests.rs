//! Unit tests for null-safe zero-copy C ABI (`librt_turb`).

use super::*;
use std::ffi::CString;

#[test]
fn test_cabi_lifecycle_step_dt_pressure_vti_and_null_guards() {
    unsafe {
        assert_eq!(rt_turb_step(std::ptr::null_mut(), std::ptr::null_mut()), -1);
        assert_eq!(rt_turb_step_dt(std::ptr::null_mut(), 0.01, std::ptr::null_mut()), -1);
        assert_eq!(rt_turb_write_vti(std::ptr::null(), std::ptr::null()), -1);
        assert!(rt_turb_velocity_ptr(std::ptr::null()).is_null());
        assert!(rt_turb_pressure_ptr(std::ptr::null()).is_null());
        assert_eq!(rt_turb_velocity_len(std::ptr::null()), 0);
        assert_eq!(rt_turb_pressure_len(std::ptr::null()), 0);

        assert!(rt_turb_create(1, 4, 4, 1600.0, 42).is_null());
        assert!(rt_turb_create(4, 4, 4, -10.0, 42).is_null());
        assert!(rt_turb_create(4, 4, 4, f64::NAN, 42).is_null());
        let h = rt_turb_create(4, 4, 4, 1600.0, 42);
        assert!(!h.is_null());
        let mut m = std::mem::zeroed::<RtTurbStepMetrics>();
        assert_eq!(rt_turb_step_dt(h, -1.0, &mut m), -2);
        assert_eq!(rt_turb_step_dt(h, f64::NAN, &mut m), -2);

        let (lo, hi) = ([1.0_f64, 1.0, 1.0], [3.5_f64, 3.5, 3.5]);
        let mut n_obs = 0usize;
        assert_eq!(rt_turb_set_obstacle_aabb(h, lo.as_ptr(), hi.as_ptr(), &mut n_obs), 0);
        assert!(n_obs > 0);
        assert_eq!(rt_turb_step_dt(h, 0.02, &mut m), 0);
        assert!(m.div_inf < 1e-13 && m.energy > 0.0);
        let f_mag = (m.obstacle_force[0].powi(2) + m.obstacle_force[1].powi(2) + m.obstacle_force[2].powi(2)).sqrt();
        assert!(f_mag > 0.0, "Brinkman obstacle force must be non-zero");
        assert_eq!(rt_turb_velocity_len(h), 3 * 64);
        assert_eq!(rt_turb_pressure_len(h), 64);
        assert!(!rt_turb_velocity_ptr(h).is_null() && !rt_turb_pressure_ptr(h).is_null());

        let bad_path = CString::new("/nonexistent_dir_rt_turb_cabi/test.vti").unwrap();
        assert_eq!(rt_turb_write_vti(h, bad_path.as_ptr()), -3);
        let ok_path = std::env::temp_dir().join("rt_turb_cabi_unit.vti");
        let ok_c = CString::new(ok_path.to_str().unwrap()).unwrap();
        assert_eq!(rt_turb_write_vti(h, ok_c.as_ptr()), 0);
        let xml = std::fs::read_to_string(&ok_path).unwrap();
        assert!(
            xml.contains("Name=\"velocity\" NumberOfComponents=\"3\"")
                && xml.contains("Name=\"pressure\"")
                && xml.contains("Name=\"vorticity_mag\"")
        );
        rt_turb_destroy(h);
    }
}
