// Surgical C++ bridge (~5% footprint, zero core duplication) for ParaView Catalyst 2
// live 3D in-situ streaming calling zero-copy null-safe Rust C ABI (`rt_turb.h`).

#include "rt_turb.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RT_TURB_HAVE_CATALYST2
#include <catalyst.hpp>
#include <conduit_cpp_to_c.hpp>
#endif

namespace rt_turb::bridges {

struct Catalyst2Config {
    std::string pipeline_script;
    std::size_t nx{4};
    std::size_t ny{4};
    std::size_t nz{4};
    double lx{6.283185307179586};
    double ly{6.283185307179586};
    double lz{6.283185307179586};
    double reynolds{1600.0};
    std::uint64_t seed{42};
};

struct ZeroCopyMeshView {
    const double* velocity_data{nullptr};
    const double* pressure_data{nullptr};
    double* vertex_speed_data{nullptr};
    std::size_t total_edges{0};
    std::size_t num_vertices{0};
    std::size_t dims[3]{0, 0, 0};
    double spacing[3]{0.0, 0.0, 0.0};
    RtTurbStepMetrics metrics{};
};

class Catalyst2Adapter {
public:
    explicit Catalyst2Adapter(const Catalyst2Config& cfg) : cfg_(cfg) {
        handle_ = rt_turb_create_box(cfg.nx, cfg.ny, cfg.nz, cfg.lx, cfg.ly, cfg.lz, cfg.reynolds, cfg.seed);
        if (!handle_) {
            throw std::runtime_error("rt_turb_create_box returned null handle");
        }
#ifdef RT_TURB_HAVE_CATALYST2
        conduit_cpp::Node init_params;
        init_params["catalyst/scripts/script/filename"].set_string(cfg_.pipeline_script);
        catalyst_initialize(conduit_cpp::c_node(&init_params));
#endif
    }

    ~Catalyst2Adapter() {
#ifdef RT_TURB_HAVE_CATALYST2
        conduit_cpp::Node fin_params;
        catalyst_finalize(conduit_cpp::c_node(&fin_params));
#endif
        if (handle_) {
            rt_turb_destroy(handle_);
            handle_ = nullptr;
        }
    }

    Catalyst2Adapter(const Catalyst2Adapter&) = delete;
    Catalyst2Adapter& operator=(const Catalyst2Adapter&) = delete;

    ZeroCopyMeshView step_and_view() {
        ZeroCopyMeshView view;
        if (rt_turb_step(handle_, &view.metrics) != 0) {
            throw std::runtime_error("rt_turb_step failed");
        }
        view.velocity_data = rt_turb_velocity_ptr(handle_);
        view.pressure_data = rt_turb_pressure_ptr(handle_);
        view.total_edges = rt_turb_velocity_len(handle_);
        view.dims[0] = cfg_.nx;
        view.dims[1] = cfg_.ny;
        view.dims[2] = cfg_.nz;
        view.spacing[0] = cfg_.lx / static_cast<double>(cfg_.nx);
        view.spacing[1] = cfg_.ly / static_cast<double>(cfg_.ny);
        view.spacing[2] = cfg_.lz / static_cast<double>(cfg_.nz);
        const std::size_t nv = view.total_edges / 3;
        vertex_speed_.resize(nv);
        for (std::size_t v = 0; v < nv; ++v) {
            const double ux = view.velocity_data[v] / view.spacing[0];
            const double uy = view.velocity_data[nv + v] / view.spacing[1];
            const double uz = view.velocity_data[2 * nv + v] / view.spacing[2];
            vertex_speed_[v] = std::sqrt(ux * ux + uy * uy + uz * uz);
        }
        view.vertex_speed_data = vertex_speed_.data();
        view.num_vertices = vertex_speed_.size();
        return view;
    }

    int export_vti_snapshot(const std::string& path) const {
        return rt_turb_write_vti(handle_, path.c_str());
    }

#ifdef RT_TURB_HAVE_CATALYST2
    void publish_step_conduit(const ZeroCopyMeshView& view) {
        conduit_cpp::Node exec_params;
        exec_params["catalyst/state/timestep"].set_uint64(view.metrics.step);
        exec_params["catalyst/state/time"].set_float64(view.metrics.step * view.metrics.dt);
        auto mesh = exec_params["catalyst/channels/grid/data"];
        exec_params["catalyst/channels/grid/type"].set_string("mesh");
        mesh["coordsets/coords/type"].set_string("uniform");
        mesh["coordsets/coords/origin/x"].set_float64(0.0);
        mesh["coordsets/coords/origin/y"].set_float64(0.0);
        mesh["coordsets/coords/origin/z"].set_float64(0.0);
        mesh["coordsets/coords/spacing/dx"].set_float64(view.spacing[0]);
        mesh["coordsets/coords/spacing/dy"].set_float64(view.spacing[1]);
        mesh["coordsets/coords/spacing/dz"].set_float64(view.spacing[2]);
        mesh["coordsets/coords/dims/i"].set_uint64(view.dims[0]);
        mesh["coordsets/coords/dims/j"].set_uint64(view.dims[1]);
        mesh["coordsets/coords/dims/k"].set_uint64(view.dims[2]);
        mesh["topologies/mesh/type"].set_string("uniform");
        mesh["topologies/mesh/coordset"].set_string("coords");
        mesh["fields/velocity/association"].set_string("vertex");
        mesh["fields/velocity/topology"].set_string("mesh");
        mesh["fields/velocity/values/u"].set_external(const_cast<double*>(view.velocity_data), view.num_vertices);
        mesh["fields/velocity/values/v"].set_external(const_cast<double*>(view.velocity_data + view.num_vertices), view.num_vertices);
        mesh["fields/velocity/values/w"].set_external(const_cast<double*>(view.velocity_data + 2 * view.num_vertices), view.num_vertices);
        mesh["fields/pressure/association"].set_string("vertex");
        mesh["fields/pressure/topology"].set_string("mesh");
        mesh["fields/pressure/values"].set_external(const_cast<double*>(view.pressure_data), view.num_vertices);
        mesh["fields/velocity_speed/association"].set_string("vertex");
        mesh["fields/velocity_speed/topology"].set_string("mesh");
        mesh["fields/velocity_speed/values"].set_external(view.vertex_speed_data, view.num_vertices);
        catalyst_execute(conduit_cpp::c_node(&exec_params));
    }
#endif

private:
    Catalyst2Config cfg_;
    RtTurbHandle* handle_{nullptr};
    std::vector<double> vertex_speed_;
};

} // namespace rt_turb::bridges
