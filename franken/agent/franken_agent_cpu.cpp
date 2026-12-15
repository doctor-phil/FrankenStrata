// franken_agent_cpu.cpp — Vendor-free reference CPU agent (DESIGN §14 conformance floor).
//
// Compiles and runs with ZERO GPU dependencies (only strata_kernels_cpu + POSIX shm/futex).
// Holds its assigned expert blobs in RAM and computes kind == 3 entries using the exact
// same CPU kernels (ExpertPool::run_split_multi / run_split_multi_native) as the primary.

#include "franken/agent/agent_loop.hpp"
#include "franken/wire/pack_identity.hpp"

#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/core/q4s_header.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace fw = franken::wire;
namespace fi = franken::ipc;
namespace fa = franken::agent;
namespace cpu = strata::kernels::cpu;

class CpuAgentBackend final : public fa::AgentBackend {
public:
    CpuAgentBackend(std::string pack_dir, std::string native_gguf, uint32_t max_slots, int threads)
        : pack_dir_(std::move(pack_dir)),
          native_gguf_(std::move(native_gguf)),
          max_slots_(max_slots),
          threads_(threads) {}

    ~CpuAgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override { return fw::AgentVendor::Cpu; }

    bool init(const fw::Geometry& g,
              const uint64_t* blob_bytes,
              fw::Caps& out_caps,
              fw::PackIdentity& out_pack,
              std::string& err) override {
        g_ = g;
        if (!cpu::expert_layout_load(pack_dir_, g.n_layers, g.n_expert, err)) {
            return false;
        }
        const cpu::ExpertLayout& lay = cpu::expert_layout();
        for (int32_t l = 0; l < g.n_layers; ++l) {
            if (lay.blob_bytes(l) != blob_bytes[l]) {
                err = "CpuAgentBackend: blob_bytes mismatch at layer " + std::to_string(l);
                return false;
            }
        }
#if defined(STRATA_HAVE_Q4S)
        if (lay.sk) {
            std::string q4s_path;
            if (native_gguf_.size() >= 7 && native_gguf_.compare(native_gguf_.size() - 7, 7, ".strata") == 0) {
                q4s_path = native_gguf_;
            } else if (!native_gguf_.empty()) {
                try {
                    strata::GgufFile head(native_gguf_);
                    if (const auto* kv = head.get("qwen4exp.strata_experts");
                        kv != nullptr && kv->type == strata::MetaType::STRING && !kv->s.empty()) {
                        std::filesystem::path rp(kv->s);
                        if (rp.is_relative()) rp = std::filesystem::path(native_gguf_).parent_path() / rp;
                        q4s_path = rp.string();
                    }
                } catch (const std::exception& ex) {
                    err = std::string("CpuAgentBackend: cannot read GGUF metadata: ") + ex.what();
                    return false;
                }
            }
            if (q4s_path.empty()) {
                err = "CpuAgentBackend: v6 Q4S pack requires --native GGUF with qwen4exp.strata_experts (or .strata path)";
                return false;
            }
            if (!fi::compute_single_file_identity(q4s_path, out_pack, err)) return false;
            strata::artifact::StrataFileReader rd;
            if (!rd.open(q4s_path, err)) return false;
            const auto& dir = rd.expert_directory();
            const size_t n_all = size_t(g.n_layers) * size_t(g.n_expert);
            if (dir.size() != n_all || lay.q4s_meta.size() != n_all) {
                err = "CpuAgentBackend: Q4S expert directory / layout size mismatch";
                return false;
            }
            q4s_sec4_off_ = rd.header().sections[4].file_offset;
            q4s_headers_.resize(n_all);
            q4s_body_off_.resize(n_all);
            q4s_body_bytes_.resize(n_all);
            for (int32_t l = 0; l < g.n_layers; ++l) {
                for (int32_t e = 0; e < g.n_expert; ++e) {
                    const size_t idx = size_t(l) * size_t(g.n_expert) + size_t(e);
                    q4s_headers_[idx] = strata::core::make_q4s_blob_header(
                        lay.q4s_meta[idx], uint32_t(l), uint32_t(e));
                    q4s_body_off_[idx] = dir[idx].body_offset;
                    q4s_body_bytes_[idx] = dir[idx].body_bytes;
                }
            }
            if (!q4s_file_.open(q4s_path, err)) return false;
        } else
#endif
        {
            if (!fi::compute_pack_identity(pack_dir_, native_gguf_, lay, out_pack, err)) {
                return false;
            }

            // Open backing file(s): experts.bin if present, else GGUF shards.
            const std::filesystem::path exp_path = std::filesystem::path(pack_dir_) / "experts.bin";
            std::error_code ec;
            if (std::filesystem::exists(exp_path, ec) && !ec) {
                if (!experts_bin_.open(exp_path.string(), err)) return false;
            } else {
                if (!lay.native || native_gguf_.empty()) {
                    err = "CpuAgentBackend: missing experts.bin and no --native GGUF shard given";
                    return false;
                }
                const std::filesystem::path shard1(native_gguf_);
                const std::filesystem::path shard_dir = shard1.parent_path();
                role_reader_.assign(size_t(3 * g.n_layers), nullptr);
                for (int32_t l = 0; l < g.n_layers; ++l) {
                    for (int r = 0; r < 3; ++r) {
                        const size_t idx = size_t(3 * l + r);
                        std::filesystem::path p = shard1;
                        if (idx < lay.gguf_file.size() && !lay.gguf_file[idx].empty()) {
                            p = shard_dir.empty() ? std::filesystem::path(lay.gguf_file[idx])
                                                  : (shard_dir / lay.gguf_file[idx]);
                        }
                        const std::string ps = p.string();
                        auto it = shard_readers_.find(ps);
                        if (it == shard_readers_.end()) {
                            auto fr = std::make_unique<fi::FileReader>();
                            if (!fr->open(ps, err)) return false;
                            fi::FileReader* raw = fr.get();
                            shard_readers_[ps] = std::move(fr);
                            role_reader_[idx] = raw;
                        } else {
                            role_reader_[idx] = it->second.get();
                        }
                    }
                }
            }
        }

        pool_ = std::make_unique<cpu::ExpertPool>(threads_, /*pin=*/false, /*host_works=*/true);

        const uint32_t total_experts = uint32_t(g.n_layers * g.n_expert);
        const uint32_t offer_slots = max_slots_ > 0 ? std::min(max_slots_, total_experts) : total_experts;
        out_caps.max_tokens_per_window = fw::kDefaultMaxTokens;
        out_caps.max_entries_per_window = fw::kDefaultMaxEntries;
        out_caps.slot_count = offer_slots;
        out_caps.vendor = uint32_t(fw::AgentVendor::Cpu);
        // CPU backend uses ggml Q8_K/Q2_0 quantizers (not q8_1), so it advertises
        // compact row return only (naturally exercising FP32 activation fallback).
        out_caps.feature_flags = fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& out_loaded,
                   std::string& err) override {
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t total = size_t(g_.n_layers) * size_t(g_.n_expert);
        slot_of_.assign(total, -1);
        blobs_.clear();
        free_slots_.clear();
        out_loaded.clear();

        const size_t limit = max_slots_ > 0 ? std::min<size_t>(pairs.size(), size_t(max_slots_))
                                            : pairs.size();
        blobs_.reserve(limit);
        out_loaded.reserve(limit);

        for (size_t i = 0; i < limit; ++i) {
            const auto [l, e] = pairs[i];
            if (l < 0 || l >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            const size_t idx = size_t(l) * size_t(g_.n_expert) + size_t(e);
            if (slot_of_[idx] >= 0) continue;

            auto buf = std::make_unique<std::vector<uint8_t>>();
            if (!read_blob(l, e, *buf, err)) return false;
            const int32_t slot = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
            slot_of_[idx] = slot;
            out_loaded.emplace_back(l, e);
        }
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) {
            err = "CpuAgentBackend::promote: (layer, expert) out of range";
            return false;
        }
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            if (slot_of_[idx] >= 0) return true;  // already resident
        }

        // Perform POSIX pread outside res_mu_ so compute_slot never blocks on I/O.
        auto buf = std::make_unique<std::vector<uint8_t>>();
        if (!read_blob(layer, expert, *buf, err)) return false;

        std::lock_guard<std::mutex> lk(res_mu_);
        if (slot_of_[idx] >= 0) return true;
        int32_t slot = -1;
        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
            blobs_[size_t(slot)] = std::move(buf);
        } else if (max_slots_ == 0 || blobs_.size() < size_t(max_slots_)) {
            slot = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
        } else {
            err = "CpuAgentBackend::promote: no free slots available";
            return false;
        }
        slot_of_[idx] = slot;
        return true;
    }

    bool demote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) {
            err = "CpuAgentBackend::demote: (layer, expert) out of range";
            return false;
        }
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        const int32_t slot = slot_of_[idx];
        if (slot < 0) return true;  // idempotent: already not resident
        slot_of_[idx] = -1;
        free_slots_.push_back(slot);
        return true;
    }

    bool compute_slot(int32_t layer,
                      int32_t n_tok,
                      int32_t k,
                      const int32_t* ids,
                      const int32_t* kind,
                      const float* x,
                      float* staging_out,
                      std::string& err) override {
        return compute_slot_ex(layer, n_tok, k, ids, kind, x, 0u, staging_out, err);
    }

    bool compute_slot_ex(int32_t layer,
                         int32_t n_tok,
                         int32_t k,
                         const int32_t* ids,
                         const int32_t* kind,
                         const void* x_data,
                         uint32_t desc_flags,
                         float* staging_out,
                         std::string& err) override {
        if ((desc_flags & fw::kDescFlagActQ8_1) != 0) {
            err = "CpuAgentBackend: q8_1 activations not supported";
            return false;
        }
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;
        const float* x = static_cast<const float*>(x_data);
        const cpu::ExpertLayout& lay = cpu::expert_layout();
        const bool native = lay.native;
        const int64_t n = int64_t(n_tok) * int64_t(k);

        if (int32_t(act_multi_.size()) < n_tok) act_multi_.resize(size_t(n_tok));
        if (native && nact_multi_.size() < size_t(n_tok) * cpu::kNativeActBytes) {
            nact_multi_.resize(size_t(n_tok) * cpu::kNativeActBytes);
        }

        for (int32_t t = 0; t < n_tok; ++t) {
            if (native && cpu::q2_native_kernels(lay.fmt[size_t(layer)].gu_type)) {
                cpu::act_quant_any(x + size_t(t) * size_t(g_.n_embd), g_.n_embd, act_multi_[size_t(t)]);
            } else if (native) {
                cpu::native_quant_act(lay.fmt[size_t(layer)], x + size_t(t) * size_t(g_.n_embd),
                                      nact_multi_.data() + size_t(t) * cpu::kNativeActBytes);
            } else {
                cpu::act_quant_q8_1(x + size_t(t) * size_t(g_.n_embd), g_.n_embd, act_multi_[size_t(t)]);
            }
        }

        // Precompute router-order compact index for every kind == 3 entry.
        int32_t compact_of[fw::kDefaultMaxEntries];
        int32_t cidx = 0;
        for (int64_t i = 0; i < n; ++i) {
            compact_of[i] = (kind[i] == 3) ? cidx++ : -1;
        }

        jobs_.clear();
        distinct_.clear();
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            for (int64_t i = 0; i < n; ++i) {
                if (kind[i] != 3) continue;
                const int32_t e = ids[i];
                if (e < 0 || e >= g_.n_expert) {
                    err = "CpuAgentBackend: expert id out of range";
                    return false;
                }
                bool seen = false;
                for (int32_t prev : distinct_) {
                    if (prev == e) { seen = true; break; }
                }
                if (seen) continue;
                distinct_.push_back(e);

                const int32_t slot = slot_of_[size_t(layer) * size_t(g_.n_expert) + size_t(e)];
                if (slot < 0) {
                    err = "CpuAgentBackend: requested (layer=" + std::to_string(layer) +
                          ", expert=" + std::to_string(e) + ") is not resident";
                    return false;
                }
                const uint8_t* blob_ptr = blobs_[size_t(slot)]->data();
                cpu::ExpertJobMulti cur{};
                cur.blob = blob_ptr;
                cur.nt = 0;
                for (int64_t j = i; j < n; ++j) {
                    if (kind[j] != 3 || ids[j] != e) continue;
                    if (cur.nt == cpu::MAXT) {
                        jobs_.push_back(cur);
                        cur = cpu::ExpertJobMulti{};
                        cur.blob = blob_ptr;
                        cur.nt = 0;
                    }
                    const int32_t tok = int32_t(j / k);
                    const int32_t dst_row = compact_out ? compact_of[j] : int32_t(j);
                    cur.act[cur.nt] = &act_multi_[size_t(tok)];
                    cur.nact[cur.nt] = native ? nact_multi_.data() + size_t(tok) * cpu::kNativeActBytes : nullptr;
                    cur.out[cur.nt] = staging_out + size_t(dst_row) * size_t(g_.n_embd);
                    ++cur.nt;
                }
                if (cur.nt > 0) jobs_.push_back(cur);
            }
        }

        for (size_t off = 0; off < jobs_.size(); off += size_t(cpu::ExpertPool::kMaxSplitMulti)) {
            const int chunk = int(std::min<size_t>(size_t(cpu::ExpertPool::kMaxSplitMulti), jobs_.size() - off));
            if (native) {
                pool_->run_split_multi_native(lay.fmt[size_t(layer)], jobs_.data() + off, chunk);
            } else {
                pool_->run_split_multi(jobs_.data() + off, chunk);
            }
        }
        return true;
    }

    void shutdown() override {
        pool_.reset();
        blobs_.clear();
        slot_of_.clear();
        free_slots_.clear();
        experts_bin_.close();
#if defined(STRATA_HAVE_Q4S)
        q4s_file_.close();
        q4s_headers_.clear();
        q4s_body_off_.clear();
        q4s_body_bytes_.clear();
#endif
        shard_readers_.clear();
        role_reader_.clear();
    }

private:
    bool read_blob(int32_t l, int32_t e, std::vector<uint8_t>& buf, std::string& err) const {
        const cpu::ExpertLayout& lay = cpu::expert_layout();
#if defined(STRATA_HAVE_Q4S)
        if (lay.sk && q4s_file_.is_open()) {
            const size_t idx = size_t(l) * size_t(g_.n_expert) + size_t(e);
            const size_t body_n = size_t(q4s_body_bytes_[idx]);
            buf.resize(strata::core::kQ4sHeaderBytes + body_n);
            std::memcpy(buf.data(), &q4s_headers_[idx], strata::core::kQ4sHeaderBytes);
            return q4s_file_.pread_exact(buf.data() + strata::core::kQ4sHeaderBytes,
                                         body_n, q4s_sec4_off_ + q4s_body_off_[idx], err);
        }
#endif
        const size_t bb = size_t(lay.blob_bytes(l));
        buf.resize(bb);
        if (experts_bin_.is_open()) {
            return experts_bin_.pread_exact(buf.data(), bb, lay.blob_offset(l, e), err);
        }
        const cpu::NativeFmt& fm = lay.fmt[size_t(l)];
        const uint64_t per[3] = {fm.up_off, fm.up_off, uint64_t(bb) - fm.down_off};
        const uint64_t at[3] = {0, fm.up_off, fm.down_off};
        for (int r = 0; r < 3; ++r) {
            const size_t ri = size_t(3 * l + r);
            const uint64_t off = lay.gguf_off[ri] + per[r] * uint64_t(e);
            if (!role_reader_[ri]->pread_exact(buf.data() + at[r], size_t(per[r]), off, err)) {
                return false;
            }
        }
        return true;
    }

    std::string pack_dir_;
    std::string native_gguf_;
    uint32_t max_slots_ = 0;
    int threads_ = 0;
    fw::Geometry g_{};
    fi::FileReader experts_bin_;
#if defined(STRATA_HAVE_Q4S)
    fi::FileReader q4s_file_;
    uint64_t q4s_sec4_off_ = 0;
    std::vector<strata::core::Q4sBlobHeader> q4s_headers_;
    std::vector<uint64_t> q4s_body_off_;
    std::vector<uint64_t> q4s_body_bytes_;
#endif
    std::unordered_map<std::string, std::unique_ptr<fi::FileReader>> shard_readers_;
    std::vector<const fi::FileReader*> role_reader_;
    std::unique_ptr<cpu::ExpertPool> pool_;
    std::mutex res_mu_;
    std::vector<int32_t> slot_of_;
    std::vector<int32_t> free_slots_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> blobs_;
    std::vector<cpu::ActQ> act_multi_;
    std::vector<uint8_t> nact_multi_;
    std::vector<cpu::ExpertJobMulti> jobs_;
    std::vector<int32_t> distinct_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string shm_name, pack_dir, native_gguf;
    uint32_t max_slots = 0;
    int threads = 0;
    uint32_t wait_ms = 30000;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--shm") shm_name = argv[i + 1];
        else if (a == "--pack") pack_dir = argv[i + 1];
        else if (a == "--native") native_gguf = argv[i + 1];
        else if (a == "--slots") max_slots = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--threads") threads = std::stoi(argv[i + 1]);
        else if (a == "--wait-ms") wait_ms = uint32_t(std::stoul(argv[i + 1]));
        else {
            std::fprintf(stderr, "franken-agent-cpu: unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (shm_name.empty() || pack_dir.empty()) {
        std::fprintf(stderr,
                     "usage: franken-agent-cpu --shm <name> --pack <dir> "
                     "[--native <shard1.gguf>] [--slots <N>] [--threads <T>] [--wait-ms <ms>]\n");
        return 2;
    }

    fa::install_agent_signal_handlers();
    CpuAgentBackend backend(pack_dir, native_gguf, max_slots, threads);
    fa::AgentLoopConfig cfg{};
    cfg.shm_name = shm_name;
    cfg.attach_timeout_ms = wait_ms;
    fa::AgentLoopStats stats{};
    std::string err;
    if (!fa::run_agent_loop(cfg, backend, stats, err)) {
        std::fprintf(stderr, "franken-agent-cpu: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
