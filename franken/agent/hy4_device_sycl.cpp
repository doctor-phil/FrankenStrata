#include "hy4_device.hpp"
#include "sy_vram_cache.h"

#include <algorithm>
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
        std::vector<vc::VramExpertGroup> groups(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            auto& g = groups[i];
            g.body = jobs[i].body;
            g.dn_off = jobs[i].entry.dn_offset;
            g.gu = jobs[i].entry.gu_code_id;
            g.dn = jobs[i].entry.dn_code_id;
            g.ntok = 1;
            g.tok[0] = jobs[i].token;
            g.pair_idx[0] = int(i);
        }
        float* z = nullptr;
        float* y = nullptr;
        hy4s::half* h = nullptr;
        vc::VramExpertGroup* dg = nullptr;
        auto release = [&] {
            sycl::free(dg, *q_); sycl::free(h, *q_);
            sycl::free(y, *q_); sycl::free(z, *q_);
        };
        try {
            z = sycl::malloc_device<float>(size_t(tokens) * kDim, *q_);
            y = sycl::malloc_device<float>(jobs.size() * kDim, *q_);
            h = sycl::malloc_device<hy4s::half>(jobs.size() * kDim, *q_);
            dg = sycl::malloc_device<vc::VramExpertGroup>(groups.size(), *q_);
            if (!z || !y || !h || !dg) throw std::bad_alloc();
            q_->memcpy(z, x, size_t(tokens) * kDim * sizeof(float));
            q_->memcpy(dg, groups.data(), groups.size() * sizeof(groups[0]));
            vc::k_vcache_gemm1_fp<1>(dg, int(groups.size()), z, h, *q_);
            vc::k_vcache_gemm2_fp<1>(dg, int(groups.size()), h, y, *q_);
            q_->memcpy(rows, y, jobs.size() * kDim * sizeof(float)).wait_and_throw();
        } catch (...) {
            q_->wait(); release(); throw;
        }
        release();
    }
private:
    std::unique_ptr<sycl::queue> q_;
    size_t capacity_ = 0;
};
}

std::unique_ptr<Device> make_device(int device, size_t reserve, int) {
    return std::make_unique<SyclDevice>(device, reserve);
}
} // namespace franken::hy4_agent
