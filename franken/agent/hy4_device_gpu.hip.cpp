#include "hy4_device.hpp"
#include "skgemm.hip.h"

#include <stdexcept>

namespace franken::hy4_agent {
namespace {
void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

template<int Code>
__device__ float dot(const uint8_t* row, const __half* x) {
    const int lane = threadIdx.x & 31;
    float sum = 0;
    for (int col = lane; col < kDim; col += 32)
        sum += hy4::skd::sk_weight<Code>(row + size_t(col / 256) * hy4::sk_sb_bytes(Code), col % 256) *
               __half2float(x[col]);
    for (int shift = 16; shift; shift >>= 1) sum += __shfl_xor(sum, shift);
    return sum;
}

__device__ float dot_code(int code, const uint8_t* row, const __half* x) {
    switch (code) {
        case 0: return dot<0>(row, x);
        case 1: return dot<1>(row, x);
        case 2: return dot<2>(row, x);
        case 3: return dot<3>(row, x);
        case 4: return dot<4>(row, x);
        case 5: return dot<5>(row, x);
        case 6: return dot<6>(row, x);
        case 8: return dot<8>(row, x);
    }
    return 0; // Host validates every codec before accepting the model.
}

__global__ void convert(const float* x, __half* z, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) z[i] = __float2half(x[i]);
}
__global__ void gate_up(const Job* jobs, const __half* x, __half* h) {
    const int j = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const Job job = jobs[j];
    const int code = job.entry.gu_code_id;
    const size_t rb = size_t(6) * hy4::sk_sb_bytes(code);
    const uint8_t* gu = job.body + 2 * kDim;
    const __half* z = x + size_t(job.token) * kDim;
    const float g = dot_code(code, gu + size_t(row) * rb, z);
    const float u = dot_code(code, gu + size_t(kDim + row) * rb, z);
    if ((threadIdx.x & 31) == 0) {
        const float sq = __half2float(reinterpret_cast<const __half*>(job.body)[row]);
        h[size_t(j) * kDim + row] = __float2half(
            fminf(g / (1.0f + expf(-g)), 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f) / sq);
    }
}
__global__ void down(const Job* jobs, const __half* h, float* rows) {
    const int j = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const Job job = jobs[j];
    const int code = job.entry.dn_code_id;
    const size_t rb = size_t(6) * hy4::sk_sb_bytes(code);
    const float y = dot_code(code, job.body + job.entry.dn_offset + size_t(row) * rb, h + size_t(j) * kDim);
    if ((threadIdx.x & 31) == 0) rows[size_t(j) * kDim + row] = y;
}

class GpuDevice final : public Device {
public:
    GpuDevice(int device, size_t reserve) : device_(device) {
        check(hipSetDevice(device_));
        size_t free = 0, total = 0;
        check(hipMemGetInfo(&free, &total));
        capacity_ = free > reserve ? free - reserve : 0;
        check(hipStreamCreate(&stream_));
    }
    ~GpuDevice() override {
        hipSetDevice(device_);
        hipStreamDestroy(stream_);
    }
    size_t capacity_bytes() const override { return capacity_; }
    uint8_t* upload(const std::vector<uint8_t>& body) override {
        // HIP/CUDA's current device is thread-local (PROMOTE runs on another thread).
        check(hipSetDevice(device_));
        uint8_t* p = nullptr;
        const auto result = hipMalloc(reinterpret_cast<void**>(&p), body.size());
#if HY4_CUDA
        if (result == cudaErrorMemoryAllocation) throw std::bad_alloc();
#else
        if (result == hipErrorOutOfMemory) throw std::bad_alloc();
#endif
        check(result);
        try { check(hipMemcpy(p, body.data(), body.size(), hipMemcpyHostToDevice)); }
        catch (...) { hipFree(p); throw; }
        return p;
    }
    void erase(uint8_t* body) override { check(hipSetDevice(device_)); check(hipFree(body)); }
    void compute(const std::vector<Job>& jobs, const float* x, int tokens, float* rows) override {
        if (jobs.empty()) return;
        check(hipSetDevice(device_));
        Job* dj = nullptr;
        float *dx = nullptr, *dy = nullptr;
        __half *z = nullptr, *h = nullptr;
        auto release = [&] { hipFree(dj); hipFree(dx); hipFree(dy); hipFree(z); hipFree(h); };
        try {
            check(hipMalloc(reinterpret_cast<void**>(&dj), jobs.size() * sizeof(Job)));
            check(hipMalloc(reinterpret_cast<void**>(&dx), size_t(tokens) * kDim * sizeof(float)));
            check(hipMalloc(reinterpret_cast<void**>(&dy), jobs.size() * kDim * sizeof(float)));
            check(hipMalloc(reinterpret_cast<void**>(&z), size_t(tokens) * kDim * sizeof(__half)));
            check(hipMalloc(reinterpret_cast<void**>(&h), jobs.size() * kDim * sizeof(__half)));
            check(hipMemcpyAsync(dj, jobs.data(), jobs.size() * sizeof(Job), hipMemcpyHostToDevice, stream_));
            check(hipMemcpyAsync(dx, x, size_t(tokens) * kDim * sizeof(float), hipMemcpyHostToDevice, stream_));
            hipLaunchKernelGGL(convert, dim3((size_t(tokens) * kDim + 255) / 256), dim3(256), 0, stream_, dx, z, size_t(tokens) * kDim);
            hipLaunchKernelGGL(gate_up, dim3(kDim / 8, jobs.size()), dim3(256), 0, stream_, dj, z, h);
            hipLaunchKernelGGL(down, dim3(kDim / 8, jobs.size()), dim3(256), 0, stream_, dj, h, dy);
            check(hipGetLastError());
            check(hipMemcpyAsync(rows, dy, jobs.size() * kDim * sizeof(float), hipMemcpyDeviceToHost, stream_));
            check(hipStreamSynchronize(stream_));
        } catch (...) { hipStreamSynchronize(stream_); release(); throw; }
        release();
    }
private:
    int device_;
    size_t capacity_ = 0;
    hipStream_t stream_ = nullptr;
};
}

std::unique_ptr<Device> make_device(int device, size_t reserve, int) {
    return std::make_unique<GpuDevice>(device, reserve);
}
} // namespace franken::hy4_agent
