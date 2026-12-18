#include "hy4_device.hpp"
#include "sy_vram_cache.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace franken::hy4_agent {
namespace {
class SyclDevice final : public Device {
public:
    SyclDevice(int device, size_t reserve) {
        const auto devices = hy4s::enum_gpu_devices();
        if (device < 0 || size_t(device) >= devices.size())
            throw std::runtime_error("Hy4 SYCL GPU device index out of range (no CPU fallback)");
        const auto& d = devices[size_t(device)];
        const auto subgroups = d.get_info<sycl::info::device::sub_group_sizes>();
        if (!d.has(sycl::aspect::usm_device_allocations) || !d.has(sycl::aspect::fp16) ||
            std::find(subgroups.begin(), subgroups.end(), size_t(16)) == subgroups.end())
            throw std::runtime_error("Hy4 SYCL worker requires device USM, FP16 and SG16");
        q_ = std::make_unique<sycl::queue>(d, [](sycl::exception_list errors) {
            for (const auto& error : errors) std::rethrow_exception(error);
        }, sycl::property::queue::in_order{});
        // Standard SYCL exposes total, not currently free, VRAM. Individual
        // allocation failures therefore truncate OPEN rather than overclaim slots.
        const uint64_t total = d.get_info<sycl::info::device::global_mem_size>();
        capacity_ = total > reserve ? size_t(total - reserve) : 0;
        std::fprintf(stderr, "Hy4 SYCL worker: %s\n", d.get_info<sycl::info::device::name>().c_str());
    }
    ~SyclDevice() override { release_scratch(); }
    size_t capacity_bytes() const override { return capacity_; }
    uint8_t* upload(const std::vector<uint8_t>& body) override {
        uint8_t* p = nullptr;
        try {
            p = sycl::malloc_device<uint8_t>(body.size(), *q_);
            if (!p) throw std::bad_alloc();
            q_->memcpy(p, body.data(), body.size()).wait_and_throw();
        } catch (const sycl::exception& e) {
            sycl::free(p, *q_);
            if (e.code() == sycl::make_error_code(sycl::errc::memory_allocation)) throw std::bad_alloc();
            throw;
        }
        catch (...) { sycl::free(p, *q_); throw; }
        return p;
    }
    void erase(uint8_t* body) override { sycl::free(body, *q_); }
    void compute(const std::vector<Job>& jobs, const float* x, int tokens, float* rows) override {
        if (jobs.empty()) return;
        namespace vc = hy4s::vcache_detail;
        // Group jobs sharing the same expert body (up to VC_GRP_MAX_T=8 tokens/group)
        // so prefill & DFly2 verify read each expert's weights from VRAM once per batch.
        groups_.clear();
        groups_.reserve(jobs.size());
        int max_ntok = 1;
        for (size_t i = 0; i < jobs.size(); ++i) {
            const Job& jb = jobs[i];
            int found = -1;
            if (tokens > 1) {
                for (size_t gi = 0; gi < groups_.size(); ++gi) {
                    const auto& g = groups_[gi];
                    if (g.body == jb.body && g.ntok < vc::VC_GRP_MAX_T) {
                        found = int(gi);
                        break;
                    }
                }
            }
            if (found >= 0) {
                auto& g = groups_[size_t(found)];
                g.tok[g.ntok] = jb.token;
                g.pair_idx[g.ntok] = int(i);
                ++g.ntok;
                if (g.ntok > max_ntok) max_ntok = g.ntok;
            } else {
                vc::VramExpertGroup g{};
                g.body = jb.body;
                g.dn_off = jb.entry.dn_offset;
                g.gu = jb.entry.gu_code_id;
                g.dn = jb.entry.dn_code_id;
                g.ntok = 1;
                g.tok[0] = jb.token;
                g.pair_idx[0] = int(i);
                groups_.push_back(g);
            }
        }
        const size_t n_jobs = jobs.size();
        const size_t n_grps = groups_.size();
        ensure_scratch(size_t(tokens), n_jobs, n_grps);

        std::memcpy(h_x_, x, size_t(tokens) * kDim * sizeof(float));
        std::memcpy(h_grps_, groups_.data(), n_grps * sizeof(vc::VramExpertGroup));
        q_->memcpy(d_z_, h_x_, size_t(tokens) * kDim * sizeof(float));
        q_->memcpy(d_grps_, h_grps_, n_grps * sizeof(vc::VramExpertGroup));
        if (max_ntok <= 1) {
            vc::k_vcache_gemm1_fp<1>(d_grps_, int(n_grps), d_z_, d_h_, *q_);
            vc::k_vcache_gemm2_fp<1>(d_grps_, int(n_grps), d_h_, d_y_, *q_);
        } else if (max_ntok <= 2) {
            vc::k_vcache_gemm1_fp<2>(d_grps_, int(n_grps), d_z_, d_h_, *q_);
            vc::k_vcache_gemm2_fp<2>(d_grps_, int(n_grps), d_h_, d_y_, *q_);
        } else if (max_ntok <= 4) {
            vc::k_vcache_gemm1_fp<4>(d_grps_, int(n_grps), d_z_, d_h_, *q_);
            vc::k_vcache_gemm2_fp<4>(d_grps_, int(n_grps), d_h_, d_y_, *q_);
        } else {
            vc::k_vcache_gemm1_fp<8>(d_grps_, int(n_grps), d_z_, d_h_, *q_);
            vc::k_vcache_gemm2_fp<8>(d_grps_, int(n_grps), d_h_, d_y_, *q_);
        }
        q_->memcpy(h_y_, d_y_, n_jobs * kDim * sizeof(float)).wait_and_throw();
        std::memcpy(rows, h_y_, n_jobs * kDim * sizeof(float));
    }
private:
    void release_scratch() {
        if (!q_) return;
        sycl::free(d_z_, *q_); d_z_ = nullptr;
        sycl::free(d_h_, *q_); d_h_ = nullptr;
        sycl::free(d_y_, *q_); d_y_ = nullptr;
        sycl::free(d_grps_, *q_); d_grps_ = nullptr;
        sycl::free(h_x_, *q_); h_x_ = nullptr;
        sycl::free(h_grps_, *q_); h_grps_ = nullptr;
        sycl::free(h_y_, *q_); h_y_ = nullptr;
        cap_tok_ = cap_jobs_ = cap_grps_ = 0;
    }
    void ensure_scratch(size_t tokens, size_t n_jobs, size_t n_grps) {
        namespace vc = hy4s::vcache_detail;
        if (tokens > cap_tok_) {
            sycl::free(d_z_, *q_); sycl::free(h_x_, *q_);
            d_z_ = nullptr; h_x_ = nullptr; cap_tok_ = 0;
            const size_t nt = std::max<size_t>(tokens, 8);
            d_z_ = sycl::malloc_device<float>(nt * kDim, *q_);
            h_x_ = sycl::malloc_host<float>(nt * kDim, *q_);
            if (!d_z_ || !h_x_) { release_scratch(); throw std::bad_alloc(); }
            cap_tok_ = nt;
        }
        if (n_jobs > cap_jobs_) {
            sycl::free(d_h_, *q_); sycl::free(d_y_, *q_); sycl::free(h_y_, *q_);
            d_h_ = nullptr; d_y_ = nullptr; h_y_ = nullptr; cap_jobs_ = 0;
            const size_t nj = std::max<size_t>(n_jobs, 128);
            d_h_ = sycl::malloc_device<hy4s::half>(nj * kDim, *q_);
            d_y_ = sycl::malloc_device<float>(nj * kDim, *q_);
            h_y_ = sycl::malloc_host<float>(nj * kDim, *q_);
            if (!d_h_ || !d_y_ || !h_y_) { release_scratch(); throw std::bad_alloc(); }
            cap_jobs_ = nj;
        }
        if (n_grps > cap_grps_) {
            sycl::free(d_grps_, *q_); sycl::free(h_grps_, *q_);
            d_grps_ = nullptr; h_grps_ = nullptr; cap_grps_ = 0;
            const size_t ng = std::max<size_t>(n_grps, 128);
            d_grps_ = sycl::malloc_device<vc::VramExpertGroup>(ng, *q_);
            h_grps_ = sycl::malloc_host<vc::VramExpertGroup>(ng, *q_);
            if (!d_grps_ || !h_grps_) { release_scratch(); throw std::bad_alloc(); }
            cap_grps_ = ng;
        }
    }

    std::unique_ptr<sycl::queue> q_;
    size_t capacity_ = 0;
    std::vector<hy4s::vcache_detail::VramExpertGroup> groups_;
    size_t cap_tok_ = 0, cap_jobs_ = 0, cap_grps_ = 0;
    float *d_z_ = nullptr, *d_y_ = nullptr;
    hy4s::half* d_h_ = nullptr;
    hy4s::vcache_detail::VramExpertGroup *d_grps_ = nullptr, *h_grps_ = nullptr;
    float *h_x_ = nullptr, *h_y_ = nullptr;
};
}

std::unique_ptr<Device> make_device(int device, size_t reserve, int) {
    return std::make_unique<SyclDevice>(device, reserve);
}
} // namespace franken::hy4_agent
