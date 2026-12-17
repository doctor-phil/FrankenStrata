#define HY4_AGENT_NO_MAIN
#include "../agent/franken_agent_hy4.cpp"
#include "franken/primary/agent_tier.hpp"
#include "strata/quant/fp16.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %d: %s (%s)\n", __LINE__, #expr, err.c_str()); std::abort(); } } while (0)

namespace {
template<class T> void put(std::vector<uint8_t>& data, size_t offset, T value) {
    std::memcpy(data.data() + offset, &value, sizeof(value));
}
struct Fixture {
    std::string path;
    std::vector<uint8_t> body;
    strata::artifact::StrataExpertEntry entry{};
    explicit Fixture(int code) {
        path = "franken-hy4-fixture-" + std::to_string(fi::now_ns()) + ".strata";
        const size_t sb = sk::superblock_bytes(static_cast<sk::SkCode>(code));
        entry.gu_code_id = entry.dn_code_id = uint8_t(code);
        entry.dn_offset = uint32_t(2 * ha::kDim + 2 * ha::kDim * 6 * sb);
        entry.body_bytes = uint32_t(entry.dn_offset + ha::kDim * 6 * sb);
        body.resize(entry.body_bytes);
        for (int d = 0; d < ha::kDim; ++d) put<uint16_t>(body, size_t(d) * 2, 0x3c00);
        for (size_t i = 2 * ha::kDim; i < body.size(); i += sb) {
            std::fill_n(body.data() + i, sb, uint8_t(0x55));
            const size_t row = (i - 2 * ha::kDim) / (6 * sb);
            put<uint16_t>(body, i, strata::quant::fp32_to_fp16(0.001f + 0.00005f * float(row % 29)));
            std::fill_n(body.data() + i + 2, 4, uint8_t(255));
        }
        const std::string manifest = "{\"arch\":\"hy4_flash\",\"num_moe_layers\":1,\"num_experts_per_layer\":512}";
        std::vector<uint8_t> frame(12);
        put<uint32_t>(frame, 0, 0xfd2fb528);
        frame[4] = 0xa0;
        put<uint32_t>(frame, 5, uint32_t(manifest.size()));
        const uint32_t block = 1u | (uint32_t(manifest.size()) << 3);
        for (int i = 0; i < 3; ++i) frame[9 + i] = uint8_t(block >> (8 * i));
        frame.insert(frame.end(), manifest.begin(), manifest.end());
        const uint64_t sec0 = 4096, sec3 = 8192, sec4 = sec3 + 512 * 32;
        std::vector<uint8_t> file(size_t(sec4) + body.size());
        const uint8_t magic[] = {'S','T','R','A','T','A',0,1};
        std::memcpy(file.data(), magic, sizeof(magic));
        put<uint16_t>(file, 14, 6);
        for (int id = 0; id < 6; ++id) {
            const size_t h = 16 + size_t(id) * 64;
            put<uint32_t>(file, h + 48, uint32_t(id));
            const uint64_t offset = id == 0 ? sec0 : id == 3 ? sec3 : id == 4 ? sec4 : 0;
            const uint64_t length = id == 0 ? frame.size() : id == 3 ? 512 * 32 : id == 4 ? body.size() : 0;
            put<uint64_t>(file, h, offset);
            put<uint64_t>(file, h + 8, length);
        }
        std::memcpy(file.data() + sec0, frame.data(), frame.size());
        for (int rank = 0; rank < 512; ++rank) {
            auto e = entry;
            e.expert_id = uint16_t((rank + 7) % 512); // File order is NOT expert-ID order.
            std::memcpy(file.data() + sec3 + size_t(rank) * sizeof(e), &e, sizeof(e));
        }
        std::memcpy(file.data() + sec4, body.data(), body.size());
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
    }
    ~Fixture() { std::filesystem::remove(path); }
};

fw::Geometry geometry(const Fixture& f) {
    fw::Geometry g{};
    g.n_layers = 1; g.n_expert = 512; g.k = 16; g.n_embd = 1536;
    g.max_tokens = fw::kDefaultMaxTokens; g.max_entries = fw::kDefaultMaxEntries;
    std::string err;
    if (!fi::compute_single_file_identity(f.path, g.pack, err)) throw std::runtime_error(err);
    return g;
}

std::vector<float> oracle(const Fixture& f, float input) {
    std::vector<float> row(ha::kDim), hidden(ha::kDim), out(ha::kDim);
    const auto code = static_cast<sk::SkCode>(f.entry.gu_code_id);
    const size_t rb = 6 * sk::superblock_bytes(code);
    for (int d = 0; d < ha::kDim; ++d) {
        sk::dequant_sk_row(f.body.data() + 2 * ha::kDim + size_t(d) * rb,code,row.data(),ha::kDim);
        float gate = 0, up = 0;
        for (float w : row) gate += w * input;
        sk::dequant_sk_row(f.body.data() + 2 * ha::kDim + size_t(ha::kDim + d) * rb,code,row.data(),ha::kDim);
        for (float w : row) up += w * input;
        hidden[size_t(d)] = std::min(gate / (1.0f + std::exp(-gate)),10.0f) * std::clamp(up,-10.0f,10.0f);
    }
#ifdef HY4_TEST_GPU
    for (float& h : hidden) h = strata::quant::fp16_to_fp32(strata::quant::fp32_to_fp16(h));
#else
    std::vector<sk::BlockQ8_1_G64> q(ha::kDim / 64);
    sk::quantize_q8_1_g64(hidden.data(),q.data(),ha::kDim);
    for (int i = 0; i < ha::kDim; ++i) hidden[size_t(i)] = float(q[size_t(i / 64)].qs[i % 64]) * q[size_t(i / 64)].d;
#endif
    for (int d = 0; d < ha::kDim; ++d) {
        sk::dequant_sk_row(f.body.data() + f.entry.dn_offset + size_t(d) * rb,code,row.data(),ha::kDim);
        float y = 0;
        for (int i = 0; i < ha::kDim; ++i) y += row[size_t(i)] * hidden[size_t(i)];
        out[size_t(d)] = y;
    }
    return out;
}

void test_backend(int code) {
    Fixture fixture(code);
    std::string err;
    Hy4AgentBackend backend(fixture.path, 1, 2);
    auto g = geometry(fixture);
    fw::Caps caps{}; fw::PackIdentity pack{};
    const uint64_t bytes = fixture.body.size();
    CHECK(backend.init(g, &bytes, caps, pack, err));
    CHECK(caps.slot_count == 1 && (caps.feature_flags & fw::kCapCompactRows));
    std::vector<std::pair<int32_t,int32_t>> loaded;
    CHECK(backend.open_fill({{0,7},{0,7},{0,8}}, loaded, err));
    CHECK(loaded.size() == 1 && loaded[0].second == 7);
    CHECK(!backend.promote(0,8,err));
    std::vector<float> x(2 * ha::kDim, 0.25f), rows(32 * ha::kDim, -999.f);
    std::fill(x.begin() + ha::kDim, x.end(), 0.5f);
    int32_t ids[32]{}, kind[32]{};
    ids[3] = ids[20] = 7; kind[3] = kind[20] = 3;
    CHECK(backend.compute_slot(0,2,16,ids,kind,x.data(),rows.data(),err));
    CHECK(rows[0] == -999.f && rows[4 * ha::kDim] == -999.f);
    for (int p : {3,20}) {
        const auto expected = oracle(fixture, p / 16 ? 0.5f : 0.25f);
        for (int d = 0; d < ha::kDim; ++d)
            CHECK(std::fabs(rows[size_t(p) * ha::kDim + d] - expected[size_t(d)]) < 0.00005f + 0.002f * std::fabs(expected[size_t(d)]));
    }
    std::vector<float> compact(2 * ha::kDim);
    CHECK(backend.compute_slot_ex(0,2,16,ids,kind,x.data(),fw::kDescFlagCompactOut,compact.data(),err));
    CHECK(compact[0] == rows[3 * ha::kDim] && compact[ha::kDim] == rows[20 * ha::kDim]);
    CHECK(!backend.compute_slot_ex(0,2,16,ids,kind,x.data(),fw::kDescFlagActQ8_1,rows.data(),err));
    CHECK(!backend.compute_slot(-1,2,16,ids,kind,x.data(),rows.data(),err));
    CHECK(backend.demote(0,7,err));
    CHECK(!backend.compute_slot(0,2,16,ids,kind,x.data(),rows.data(),err));
    CHECK(backend.promote(0,8,err));
    ids[3] = ids[20] = 8;
    CHECK(backend.compute_slot(0,2,16,ids,kind,x.data(),rows.data(),err));
    CHECK(!backend.demote(1,8,err));
    CHECK(backend.demote(0,8,err));
    CHECK(backend.promote(0,7,err)); // Freed capacity is reusable.
    std::printf("Hy4 backend codec %d: passed\n", code);
}

void test_ipc() {
    Fixture f(2);
    std::string err;
    const auto g = geometry(f);
    const std::string name = "hy4-" + std::to_string(fi::now_ns());
    bool agent_ok = false;
    std::string agent_error;
    std::thread worker([&] {
        Hy4AgentBackend backend(f.path, 1, 2);
        fa::AgentLoopConfig cfg{}; cfg.shm_name = name; cfg.verbose = false;
        fa::AgentLoopStats stats{};
        agent_ok = fa::run_agent_loop(cfg, backend, stats, agent_error);
    });
    franken::primary::AgentTier tier;
    franken::primary::AgentSpec spec{name,1};
    std::vector<uint8_t> claimed(512);
    const bool opened = tier.open(spec,g,{uint64_t(f.body.size())},{{0,7}},claimed,30000,30000,30000,err);
    if (!opened) { tier.close(); worker.join(); CHECK(opened); }
    CHECK(tier.holds(0,7) && tier.uses_compact_rows());
    std::vector<float> x(ha::kDim,0.25f), out(16 * ha::kDim,-1.f);
    int32_t ids[16]{}, kind[16]{}; ids[5] = 7; kind[5] = 3;
    CHECK(tier.launch(0,x.data(),ids,1,16,kind,false));
    std::vector<int32_t> salvaged;
    CHECK(tier.finish(out.data(),salvaged) && salvaged.empty());
    CHECK(std::fabs(out[5 * ha::kDim] - oracle(f,0.25f)[0]) < 0.001f);
    CHECK(tier.send_demote(0,7));
    CHECK(tier.send_promote(0,8));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!tier.holds(0,8) && std::chrono::steady_clock::now() < deadline) {
        tier.poll_control_acks();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(!tier.holds(0,7) && tier.holds(0,8));
    tier.close();
    worker.join();
    err = agent_error;
    CHECK(agent_ok);
}
}

int main() {
    for (int code : {0,1,2,3,4,5,6,8}) test_backend(code);
    test_ipc();
    std::puts("Hy4 residency, numerical, compact-row and IPC tests passed");
}
