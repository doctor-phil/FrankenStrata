#pragma once

#include "strata/artifact/strata_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace franken::hy4_agent {

constexpr int kDim = 1536;
constexpr int kExperts = 512;
constexpr int kTopK = 16;

struct Job {
    const uint8_t* body;
    strata::artifact::StrataExpertEntry entry;
    int token;
};

// GPU implementations own quantized device bodies, not host mirrors. All operations
// finish before returning; the caller serializes compute/erase with residency changes.
class Device {
public:
    virtual ~Device() = default;
    virtual size_t capacity_bytes() const = 0;
    virtual uint8_t* upload(const std::vector<uint8_t>& body) = 0;
    virtual void erase(uint8_t* body) = 0;
    virtual void compute(const std::vector<Job>& jobs, const float* x, int tokens, float* rows) = 0;
};

std::unique_ptr<Device> make_device(int device, size_t reserve_bytes, int threads);

} // namespace franken::hy4_agent
