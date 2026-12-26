#ifndef RT_TURB_H
#define RT_TURB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RtTurbHandle RtTurbHandle;

typedef struct RtTurbStepMetrics {
    uint64_t step;
    double dt;
    double energy;
    double helicity;
    double enstrophy;
    double div_inf;
    double alpha;
    double g_cusp;
    double e_sgs;
    double s_th;
    double bernstein_min;
    double wall_tau;
    double obstacle_force[3];
    int64_t momentum_drift_low;
    uint8_t lts_level;
    uint8_t mode_dense;
} RtTurbStepMetrics;

RtTurbHandle* rt_turb_create(size_t nx, size_t ny, size_t nz, double reynolds, uint64_t seed);
RtTurbHandle* rt_turb_create_box(
    size_t nx, size_t ny, size_t nz, double lx, double ly, double lz, double reynolds, uint64_t seed
);
int rt_turb_step(RtTurbHandle* handle, RtTurbStepMetrics* out_metrics);
int rt_turb_step_dt(RtTurbHandle* handle, double dt, RtTurbStepMetrics* out_metrics);
int rt_turb_set_obstacle_aabb(
    RtTurbHandle* handle, const double bmin[3], const double bmax[3], size_t* out_edges
);
const double* rt_turb_velocity_ptr(const RtTurbHandle* handle);
size_t rt_turb_velocity_len(const RtTurbHandle* handle);
const double* rt_turb_pressure_ptr(const RtTurbHandle* handle);
size_t rt_turb_pressure_len(const RtTurbHandle* handle);
int rt_turb_write_vti(const RtTurbHandle* handle, const char* path);
void rt_turb_destroy(RtTurbHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* RT_TURB_H */
