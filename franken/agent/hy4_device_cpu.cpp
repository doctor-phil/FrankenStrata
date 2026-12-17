#include "hy4_device.hpp"
#include "hy4_cpu_experts.h"
#include "strata/quant/fp16.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace franken::hy4_agent {
namespace {
namespace sk = strata::quant::sk;

class CpuDevice final : public Device {
public:
    CpuDevice(size_t reserve, int threads)
        : threads_(threads > 0 ? threads : hy4::CpuExperts::default_threads()) {
        const uint64_t available = hy4::CpuExperts::ram_available_bytes();
        capacity_ = available > reserve ? size_t(available - reserve) : 0;
    }
    size_t capacity_bytes() const override { return capacity_; }
    uint8_t* upload(const std::vector<uint8_t>& body) override {
        auto* p = new uint8_t[body.size()];
        std::memcpy(p, body.data(), body.size());
        return p;
    }
    void erase(uint8_t* body) override { delete[] body; }

    template<class F> void parallel_rows(size_t rows, F fn) {
        std::atomic<size_t> next{0};
        auto run = [&] {
            for (;;) {
                const size_t first = next.fetch_add(16);
                if (first >= rows) return;
                for (size_t r = first; r < std::min(rows, first + 16); ++r) fn(r);
            }
        };
        std::vector<std::thread> pool;
        const int n = std::min<int>(threads_, int((rows + 15) / 16));
        // Join even if creation of a later thread fails.
        try {
            for (int i = 1; i < n; ++i) pool.emplace_back(run);
        } catch (...) {
            for (auto& t : pool) t.join();
            throw;
        }
        run();
        for (auto& t : pool) t.join();
    }

    void compute(const std::vector<Job>& jobs, const float* x, int tokens, float* rows) override {
        if (jobs.empty()) return;
        constexpr int groups = kDim / 64;
        std::vector<sk::BlockQ8_1_G64> z(size_t(tokens) * groups), hq(jobs.size() * groups);
        std::vector<float> gu(jobs.size() * 2 * kDim), h(jobs.size() * kDim);
        for (int t = 0; t < tokens; ++t)
            sk::quantize_q8_1_g64(x + size_t(t) * kDim, z.data() + size_t(t) * groups, kDim);
        parallel_rows(jobs.size() * 2 * kDim, [&](size_t i) {
            const auto& job = jobs[i / (2 * kDim)];
            const auto code = static_cast<sk::SkCode>(job.entry.gu_code_id);
            const size_t rb = (kDim / 256) * sk::superblock_bytes(code);
            gu[i] = sk::dot_sk_q8_1_row(job.body + 2 * kDim + (i % (2 * kDim)) * rb,
                                       code, z.data() + size_t(job.token) * groups, kDim);
        });
        for (size_t j = 0; j < jobs.size(); ++j) {
            for (int d = 0; d < kDim; ++d) {
                uint16_t bits;
                std::memcpy(&bits, jobs[j].body + 2 * d, sizeof(bits));
                const float gate = gu[j * 2 * kDim + d], up = gu[j * 2 * kDim + kDim + d];
                h[j * kDim + d] = std::min(gate / (1.0f + std::exp(-gate)), 10.0f) *
                    std::clamp(up, -10.0f, 10.0f) / strata::quant::fp16_to_fp32(bits);
            }
            sk::quantize_q8_1_g64(h.data() + j * kDim, hq.data() + j * groups, kDim);
        }
        parallel_rows(jobs.size() * kDim, [&](size_t i) {
            const size_t j = i / kDim;
            const auto& job = jobs[j];
            const auto code = static_cast<sk::SkCode>(job.entry.dn_code_id);
            const size_t rb = (kDim / 256) * sk::superblock_bytes(code);
            rows[i] = sk::dot_sk_q8_1_row(job.body + job.entry.dn_offset + (i % kDim) * rb,
                                         code, hq.data() + j * groups, kDim);
        });
    }
private:
    size_t capacity_ = 0;
    int threads_;
};
}

std::unique_ptr<Device> make_device(int device, size_t reserve, int threads) {
    if (device != 0) throw std::runtime_error("CPU worker only accepts --device 0");
    return std::make_unique<CpuDevice>(reserve, threads);
}
} // namespace franken::hy4_agent
