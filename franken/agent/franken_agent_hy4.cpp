// Hy4 routed experts: one runtime per process, shared IPC and residency protocol.
#include "franken/agent/agent_loop.hpp"
#include "hy4_device.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fw = franken::wire;
namespace fi = franken::ipc;
namespace fa = franken::agent;
namespace ha = franken::hy4_agent;
namespace sk = strata::quant::sk;

class Hy4AgentBackend final : public fa::AgentBackend {
public:
    Hy4AgentBackend(std::string path, uint32_t slots, int threads, int device = 0,
                    size_t reserve = size_t(512) << 20)
        : path_(std::move(path)), requested_slots_(slots), threads_(threads),
          device_index_(device), reserve_(reserve) {}
    ~Hy4AgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override {
#if defined(HY4_AGENT_SYCL)
        return fw::AgentVendor::Sycl;
#elif defined(HY4_AGENT_HIP)
        return fw::AgentVendor::Hip;
#elif defined(HY4_AGENT_CUDA)
        return fw::AgentVendor::Cuda;
#else
        return fw::AgentVendor::Cpu;
#endif
    }

    bool init(const fw::Geometry& g, const uint64_t* blob_bytes, fw::Caps& caps,
              fw::PackIdentity& pack, std::string& err) override {
        g_ = g;
        if (g.n_layers <= 0 || g.n_layers > 41 || g.n_expert != ha::kExperts ||
            g.n_embd != ha::kDim || g.k != ha::kTopK) {
            err = "Hy4 worker: geometry mismatch";
            return false;
        }
        if (!fi::compute_single_file_identity(path_, pack, err) || !reader_.open(path_, err)) return false;
        const auto& dir = reader_.expert_directory();
        const size_t total = size_t(g.n_layers) * ha::kExperts;
        if (dir.size() != total) { err = "Hy4 worker: directory length mismatch"; return false; }
        dir_index_.assign(total, -1);
        size_t largest = 0;
        uint64_t total_body_bytes = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            size_t layer_max = 0;
            for (int rank = 0; rank < ha::kExperts; ++rank) {
                const size_t di = size_t(l) * ha::kExperts + rank;
                const auto& e = dir[di];
                const size_t gu = sk::superblock_bytes(static_cast<sk::SkCode>(e.gu_code_id));
                const size_t dn = sk::superblock_bytes(static_cast<sk::SkCode>(e.dn_code_id));
                const auto& section = reader_.header().sections[4];
                if (e.expert_id >= ha::kExperts || !gu || !dn ||
                    e.dn_offset != 2 * ha::kDim + size_t(2 * ha::kDim) * 6 * gu ||
                    e.body_bytes < e.dn_offset + size_t(ha::kDim) * 6 * dn ||
                    e.body_offset > section.byte_length ||
                    e.body_bytes > section.byte_length - e.body_offset) {
                    err = "Hy4 worker: invalid expert body layout or unsupported codec";
                    return false;
                }
                const size_t index = size_t(l) * ha::kExperts + e.expert_id;
                if (dir_index_[index] >= 0) { err = "Hy4 worker: duplicate expert ID"; return false; }
                dir_index_[index] = int(di);
                layer_max = std::max(layer_max, size_t(e.body_bytes));
                total_body_bytes += uint64_t(e.body_bytes);
            }
            if (layer_max != blob_bytes[l]) { err = "Hy4 worker: blob_bytes mismatch"; return false; }
            largest = std::max(largest, layer_max);
        }
        try { device_ = ha::make_device(device_index_, reserve_, threads_); }
        catch (const std::exception& e) { err = e.what(); return false; }
        // Size advertised slots by mean expert size including ~15% GPU allocator/page
        // overhead (e.g. Level Zero / WDDM alignment) so workers never spill into PCIe
        // shared memory on Windows while still utilizing ~90% of device VRAM.
        const auto est_alloc = [](size_t raw) -> size_t {
            return raw + (raw / 7) + 65536u;
        };
        const size_t mean_body = est_alloc(std::max<size_t>(1, size_t(total_body_bytes / std::max<size_t>(1, total))));
        const size_t available = device_->capacity_bytes() / mean_body;
        max_slots_ = uint32_t(std::min(total, available));
        if (requested_slots_) max_slots_ = std::min(max_slots_, requested_slots_);
        if (!max_slots_) { err = "Hy4 worker: no expert fits the memory budget"; return false; }
        resident_.assign(total, nullptr);
        resident_bytes_.assign(total, 0);
        used_bytes_ = 0;
        caps = {};
        caps.max_tokens_per_window = fw::kDefaultMaxTokens;
        caps.max_entries_per_window = fw::kDefaultMaxEntries;
        caps.slot_count = max_slots_;
        caps.vendor = uint32_t(vendor());
        caps.feature_flags = fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& loaded, std::string& err) override {
        std::lock_guard<std::mutex> lock(mu_);
        clear_resident();
        loaded.clear();
        for (const auto& pair : pairs) {
            if (!valid(pair.first, pair.second)) { err = "Hy4 worker: OPEN index out of bounds"; return false; }
            const size_t index = key(pair.first, pair.second);
            if (resident_[index]) continue;
            if (count_ == max_slots_) break;
            if (!load(index, err)) {
                // A short allocation is reported in OPEN_ACK, never claimed as resident.
                if (allocation_failed_) { err.clear(); break; }
                return false;
            }
            loaded.push_back(pair);
        }
        if (!loaded.empty()) {
            const size_t index = key(loaded.front().first, loaded.front().second);
            const auto& ent = reader_.expert_directory()[size_t(dir_index_[index])];
            std::vector<float> x(8 * ha::kDim, 0.0f), y(8 * ha::kDim);
            // Warm every grouped multi-token kernel template (NT=1,2,4,8) before OPEN_ACK
            // so first prefill or DFly2 verify never triggers a mid-generation JIT stall.
            for (int nt : {1, 2, 4, 8}) {
                std::vector<ha::Job> jobs;
                jobs.reserve(size_t(nt));
                for (int t = 0; t < nt; ++t) jobs.push_back({resident_[index], ent, t});
                try { device_->compute(jobs, x.data(), nt, y.data()); }
                catch (const std::exception& e) { err = e.what(); return false; }
            }
        }
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        if (!valid(layer, expert)) { err = "Hy4 worker: PROMOTE index out of bounds"; return false; }
        const size_t index = key(layer, expert);
        std::vector<uint8_t> body;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (resident_[index]) return true;
            if (count_ >= max_slots_) { err = "Hy4 worker: no free slots"; return false; }
        }
        // AgentLoop calls PROMOTE on its refill thread; do disk I/O outside the
        // compute lock, then publish only after the device copy has completed.
        const auto& entry = reader_.expert_directory()[size_t(dir_index_[index])];
        if (!body_reader_.is_open() && !body_reader_.open(path_, err)) return false;
        body.resize(entry.body_bytes);
        if (!body_reader_.pread_exact(body.data(), body.size(),
                reader_.header().sections[4].file_offset + entry.body_offset, err)) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (resident_[index]) return true;
        if (count_ >= max_slots_) { err = "Hy4 worker: no free slots"; return false; }
        const size_t alloc_b = body.size() + (body.size() / 7) + 65536u;
        if (used_bytes_ + alloc_b > device_->capacity_bytes()) { err = "Hy4 worker: device memory budget full"; return false; }
        try { resident_[index] = device_->upload(body); }
        catch (const std::exception& e) { err = e.what(); return false; }
        resident_bytes_[index] = alloc_b;
        used_bytes_ += alloc_b;
        ++count_;
        return true;
    }

    bool demote(int32_t layer, int32_t expert, std::string& err) override {
        if (!valid(layer, expert)) { err = "Hy4 worker: DEMOTE index out of bounds"; return false; }
        std::lock_guard<std::mutex> lock(mu_);
        const size_t idx = key(layer, expert);
        auto& body = resident_[idx];
        if (body) {
            device_->erase(body);
            body = nullptr;
            used_bytes_ = used_bytes_ >= resident_bytes_[idx] ? (used_bytes_ - resident_bytes_[idx]) : 0;
            resident_bytes_[idx] = 0;
            --count_;
        }
        return true;
    }

    bool compute_slot(int32_t layer, int32_t tokens, int32_t k, const int32_t* ids,
                      const int32_t* kind, const float* x, float* rows, std::string& err) override {
        return compute_slot_ex(layer, tokens, k, ids, kind, x, 0, rows, err);
    }
    bool compute_slot_ex(int32_t layer, int32_t tokens, int32_t k, const int32_t* ids,
                         const int32_t* kind, const void* x, uint32_t flags,
                         float* rows, std::string& err) override {
        if (!valid(layer, 0) || tokens <= 0 || tokens > int(fw::kDefaultMaxTokens) ||
            k != ha::kTopK || (flags & ~fw::kDescFlagCompactOut)) {
            err = "Hy4 worker: invalid window or activation flags";
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (!device_) { err = "Hy4 worker: not initialized"; return false; }
        std::vector<ha::Job> jobs;
        std::vector<int> destinations;
        for (int p = 0; p < tokens * k; ++p) {
            if (kind[p] != 3) continue;
            if (!valid(layer, ids[p]) || !resident_[key(layer, ids[p])]) {
                err = "Hy4 worker: requested expert not resident"; return false;
            }
            const size_t index = key(layer, ids[p]);
            destinations.push_back((flags & fw::kDescFlagCompactOut) ? int(jobs.size()) : p);
            jobs.push_back({resident_[index], reader_.expert_directory()[size_t(dir_index_[index])], p / k});
        }
        std::vector<float> compact(jobs.size() * ha::kDim);
        try { device_->compute(jobs, static_cast<const float*>(x), tokens, compact.data()); }
        catch (const std::exception& e) { err = e.what(); return false; }
        for (size_t i = 0; i < jobs.size(); ++i)
            std::copy_n(compact.data() + i * ha::kDim, ha::kDim, rows + size_t(destinations[i]) * ha::kDim);
        return true;
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lock(mu_);
        clear_resident();
        device_.reset();
        reader_.close();
        body_reader_.close();
    }
private:
    bool valid(int l, int e) const { return l >= 0 && l < g_.n_layers && e >= 0 && e < ha::kExperts; }
    size_t key(int l, int e) const { return size_t(l) * ha::kExperts + size_t(e); }
    void clear_resident() {
        for (size_t i = 0; i < resident_.size(); ++i) {
            if (resident_[i]) { device_->erase(resident_[i]); resident_[i] = nullptr; }
            if (i < resident_bytes_.size()) resident_bytes_[i] = 0;
        }
        used_bytes_ = 0;
        count_ = 0;
    }
    bool load(size_t index, std::string& err) {
        allocation_failed_ = false;
        const size_t raw_need = size_t(reader_.expert_directory()[size_t(dir_index_[index])].body_bytes);
        const size_t need = raw_need + (raw_need / 7) + 65536u;
        if (used_bytes_ + need > device_->capacity_bytes()) {
            allocation_failed_ = true;
            err = "Hy4 worker: device memory budget reached";
            return false;
        }
        std::vector<uint8_t> body;
        if (!reader_.read_expert_body(size_t(dir_index_[index]), body, err)) return false;
        try { resident_[index] = device_->upload(body); }
        catch (const std::bad_alloc&) { allocation_failed_ = true; err = "Hy4 worker: allocation failed"; return false; }
        catch (const std::exception& e) { err = e.what(); return false; }
        resident_bytes_[index] = need;
        used_bytes_ += need;
        ++count_;
        return true;
    }
    std::string path_;
    uint32_t requested_slots_, max_slots_ = 0, count_ = 0;
    int threads_, device_index_;
    size_t reserve_, used_bytes_ = 0;
    bool allocation_failed_ = false;
    fw::Geometry g_{};
    std::mutex mu_;
    strata::artifact::StrataFileReader reader_;
    fi::FileReader body_reader_;
    std::unique_ptr<ha::Device> device_;
    std::vector<int> dir_index_;
    std::vector<uint8_t*> resident_;
    std::vector<size_t> resident_bytes_;
};
} // namespace

#ifndef HY4_AGENT_NO_MAIN
int main(int argc, char** argv) {
    std::string shm, model;
    uint32_t slots = 0, wait_ms = 30000;
    int threads = 0, device = 0;
    size_t reserve = size_t(3072) << 20;
    try {
        if ((argc % 2) == 0) throw std::invalid_argument("every option needs a value");
        for (int i = 1; i < argc; i += 2) {
            const std::string a = argv[i], value = argv[i + 1];
            auto number = [&]() {
                size_t used = 0;
                if (value.empty() || value[0] == '-') throw std::invalid_argument("negative or empty numeric option");
                const auto n = std::stoull(value, &used);
                if (used != value.size() || n > UINT32_MAX) throw std::invalid_argument("invalid numeric option");
                return uint32_t(n);
            };
            if (a == "--shm") shm = value;
            else if (a == "--model" || a == "--pack" || a == "--native") model = value;
            else if (a == "--slots") slots = number();
            else if (a == "--threads") { const auto n = number(); if (n > INT32_MAX) throw std::invalid_argument("threads too large"); threads = int(n); }
            else if (a == "--device") { const auto n = number(); if (n > INT32_MAX) throw std::invalid_argument("device too large"); device = int(n); }
            else if (a == "--reserve-mib") reserve = size_t(number()) << 20;
            else if (a == "--wait-ms") wait_ms = number();
            else throw std::invalid_argument("unknown option: " + a);
        }
        if (shm.empty() || model.empty()) throw std::invalid_argument(
            "usage: franken-agent-hy4-{cpu,sycl,hip,cuda} --shm NAME --model FILE [--device N] [--slots N] [--reserve-mib N] [--threads N]");
        fa::install_agent_signal_handlers();
        Hy4AgentBackend backend(model, slots, threads, device, reserve);
        fa::AgentLoopConfig cfg{};
        cfg.shm_name = shm;
        cfg.attach_timeout_ms = wait_ms;
        fa::AgentLoopStats stats{};
        std::string err;
        if (!fa::run_agent_loop(cfg, backend, stats, err)) throw std::runtime_error(err);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "franken-agent-hy4: %s\n", e.what());
        return 1;
    }
    return 0;
}
#endif
