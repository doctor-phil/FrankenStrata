// franken_ipc.cpp — Cross-OS shared-memory lifecycle, cross-process wake, and wait loops.

#include "franken/wire/franken_ipc.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <linux/futex.h>
#    include <sys/syscall.h>
#  elif defined(__APPLE__)
#    include <semaphore.h>
#  endif
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#endif

namespace franken {
namespace ipc {

static_assert(sizeof(std::atomic<uint32_t>) == 4, "atomic<uint32_t> must be 32-bit for futex");
static_assert(sizeof(std::atomic<uint64_t>) == 8, "atomic<uint64_t> must be 64-bit");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "franken_ipc low-word futex assumes little-endian layout");
#endif

#if defined(_WIN32) || defined(__APPLE__)
namespace {

struct WakeRegistration {
    const uint8_t* base = nullptr;
    const uint8_t* end = nullptr;
    void* doorbell_handle = nullptr;
    void* slot_handle = nullptr;
};

std::mutex& wake_registry_mutex() {
    static std::mutex mu;
    return mu;
}

std::vector<WakeRegistration>& wake_registry() {
    static std::vector<WakeRegistration> reg;
    return reg;
}

void register_wake_handles(const uint8_t* base, uint64_t size, void* db_h, void* sl_h) {
    if (base == nullptr || size == 0) return;
    std::lock_guard<std::mutex> lk(wake_registry_mutex());
    wake_registry().push_back(WakeRegistration{base, base + size, db_h, sl_h});
}

void unregister_wake_handles(const uint8_t* base) {
    if (base == nullptr) return;
    std::lock_guard<std::mutex> lk(wake_registry_mutex());
    auto& r = wake_registry();
    r.erase(std::remove_if(r.begin(), r.end(),
                           [base](const WakeRegistration& e) { return e.base == base; }),
            r.end());
}

void* lookup_wake_handle(const void* addr) {
    const auto* p = static_cast<const uint8_t*>(addr);
    std::lock_guard<std::mutex> lk(wake_registry_mutex());
    for (const auto& e : wake_registry()) {
        if (p >= e.base && p < e.end) {
            const size_t off = size_t(p - e.base);
            // ControlBlock sits at offset 0 (doorbell_seq lives inside ControlBlock);
            // DescriptorHeader slots live past sizeof(ControlBlock).
            return off < sizeof(wire::ControlBlock) ? e.doorbell_handle : e.slot_handle;
        }
    }
    return nullptr;
}

#if defined(_WIN32)
std::string win32_error_string(DWORD code) {
    char buf[256];
    const DWORD n = ::FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, 0, buf, DWORD(sizeof(buf)), nullptr);
    if (n == 0) return "Win32 error " + std::to_string(code);
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

std::string win32_local_name(const char* prefix, const std::string& norm) {
    const std::string body = (!norm.empty() && norm[0] == '/') ? norm.substr(1) : norm;
    return std::string("Local\\") + prefix + body;
}
#elif defined(__APPLE__)
std::string mac_sem_name(char kind, const std::string& norm) {
    // macOS PSHMNAMLEN is 31 bytes including NUL (max 30 chars). Use a deterministic
    // 16-hex FNV-1a digest so semaphore names are always 22 chars and collision-free.
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : norm) {
        h ^= uint64_t(c);
        h *= 1099511628211ull;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "/fk_%c_%016llx", kind, (unsigned long long)h);
    return std::string(buf);
}
#endif

}  // namespace
#endif  // defined(_WIN32) || defined(__APPLE__)

SegmentPlan compute_segment_plan(const wire::Geometry& g) {
    SegmentPlan p{};
    p.layout = wire::compute_layout(g);

    uint64_t cur = p.layout.var_offset;
    p.blob_bytes_offset = cur;
    cur = wire::align_up(cur + uint64_t(std::max<int32_t>(0, g.n_layers)) * sizeof(uint64_t), 64);

    p.primary_pairs_offset = cur;
    const uint64_t total_experts =
        uint64_t(std::max<int32_t>(0, g.n_layers)) * uint64_t(std::max<int32_t>(0, g.n_expert));
    p.primary_pairs_bytes = total_experts * 2ull * sizeof(int32_t);
    cur = wire::align_up(cur + p.primary_pairs_bytes, 64);

    p.agent_bitmap_offset = cur;
    p.agent_bitmap_bytes = bitmap_words(g.n_layers, g.n_expert) * sizeof(uint64_t);
    cur = wire::align_up(cur + p.agent_bitmap_bytes, 64);

    p.agent_error_offset = cur;
    p.agent_error_bytes = kErrorTextCapacity;
    cur = wire::align_up(cur + p.agent_error_bytes, 64);

    p.total_bytes = cur;
    p.layout.total_bytes = cur;
    return p;
}

uint64_t now_ns() {
    const auto d = std::chrono::steady_clock::now().time_since_epoch();
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
}

void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#  if defined(_MSC_VER)
    __yield();
#  else
    asm volatile("yield" ::: "memory");
#  endif
#else
    std::this_thread::yield();
#endif
}

void sleep_us(uint64_t us) {
    std::this_thread::sleep_for(std::chrono::microseconds(us));
}

uint64_t current_pid() {
#if defined(_WIN32)
    return uint64_t(::GetCurrentProcessId());
#else
    return uint64_t(::getpid());
#endif
}

// ---------------------------------------------------------------------------
// Portable FileReader (POSIX pread / Win32 OVERLAPPED ReadFile)
// ---------------------------------------------------------------------------

FileReader::~FileReader() { close(); }

FileReader::FileReader(FileReader&& other) noexcept
#if defined(_WIN32)
    : handle_(other.handle_) {
    other.handle_ = nullptr;
}
#else
    : fd_(other.fd_) {
    other.fd_ = -1;
}
#endif

FileReader& FileReader::operator=(FileReader&& other) noexcept {
    if (this != &other) {
        close();
#if defined(_WIN32)
        handle_ = other.handle_;
        other.handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }
    return *this;
}

bool FileReader::is_open() const {
#if defined(_WIN32)
    return handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE;
#else
    return fd_ >= 0;
#endif
}

bool FileReader::open(const std::string& path, std::string& err) {
    close();
#if defined(_WIN32)
    HANDLE h = ::CreateFileA(
        path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path + ": " + win32_error_string(::GetLastError());
        return false;
    }
    handle_ = h;
    return true;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    fd_ = fd;
    return true;
#endif
}

void FileReader::close() {
#if defined(_WIN32)
    if (handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE) {
        ::CloseHandle(static_cast<HANDLE>(handle_));
    }
    handle_ = nullptr;
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

bool FileReader::pread_exact(void* dst, size_t n, uint64_t offset, std::string& err) const {
    if (!is_open()) {
        err = "FileReader::pread_exact: file is not open";
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
#if defined(_WIN32)
    HANDLE h = static_cast<HANDLE>(handle_);
    while (done < n) {
        const size_t chunk = std::min<size_t>(n - done, size_t(1u << 30));
        const uint64_t pos = offset + uint64_t(done);
        OVERLAPPED ov{};
        ov.Offset = DWORD(pos & 0xffffffffull);
        ov.OffsetHigh = DWORD(pos >> 32);
        DWORD got = 0;
        if (!::ReadFile(h, out + done, DWORD(chunk), &got, &ov)) {
            err = "ReadFile failed: " + win32_error_string(::GetLastError());
            return false;
        }
        if (got == 0) {
            err = "unexpected EOF in ReadFile";
            return false;
        }
        done += size_t(got);
    }
    return true;
#else
    while (done < n) {
        const ssize_t r = ::pread(fd_, out + done, n - done, off_t(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "unexpected EOF in pread";
            return false;
        }
        done += size_t(r);
    }
    return true;
#endif
}

// ---------------------------------------------------------------------------
// Cross-process wait / wake primitives
// ---------------------------------------------------------------------------

bool futex_wait_word(std::atomic<uint32_t>* word, uint32_t expected, uint64_t timeout_ns) {
#if defined(__linux__)
    struct timespec ts{};
    struct timespec* tsp = nullptr;
    if (timeout_ns > 0) {
        ts.tv_sec = time_t(timeout_ns / 1000000000ull);
        ts.tv_nsec = long(timeout_ns % 1000000000ull);
        tsp = &ts;
    }
    // Non-private FUTEX_WAIT (NOT FUTEX_WAIT_PRIVATE) so host primary and
    // containerized SYCL agent synchronize across shared /dev/shm.
    const long rc = ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(word),
                              FUTEX_WAIT, expected, tsp, nullptr, 0);
    if (rc == 0) return true;
    if (errno == EAGAIN || errno == EINTR) return true;
    return false;
#elif defined(_WIN32)
    if (word->load(std::memory_order_acquire) != expected) return true;
    HANDLE ev = static_cast<HANDLE>(lookup_wake_handle(word));
    const uint64_t end_ns = timeout_ns > 0 ? (now_ns() + timeout_ns) : 0ull;
    while (word->load(std::memory_order_acquire) == expected) {
        DWORD wait_ms = 2;
        if (timeout_ns > 0) {
            const uint64_t t = now_ns();
            if (t >= end_ns) return false;
            const uint64_t rem_ns = end_ns - t;
            const uint64_t rem_ms = (rem_ns + 999999ull) / 1000000ull;
            wait_ms = DWORD(std::min<uint64_t>(std::max<uint64_t>(1, rem_ms), 5));
        }
        if (ev != nullptr) {
            const DWORD rc = ::WaitForSingleObject(ev, wait_ms);
            if (rc == WAIT_OBJECT_0) {
                if (word->load(std::memory_order_acquire) != expected) return true;
            }
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    return true;
#elif defined(__APPLE__)
    if (word->load(std::memory_order_acquire) != expected) return true;
    auto* sem = static_cast<sem_t*>(lookup_wake_handle(word));
    const uint64_t end_ns = timeout_ns > 0 ? (now_ns() + timeout_ns) : 0ull;
    while (word->load(std::memory_order_acquire) == expected) {
        if (sem != nullptr && ::sem_trywait(sem) == 0) {
            if (word->load(std::memory_order_acquire) != expected) return true;
        }
        if (timeout_ns > 0) {
            const uint64_t t = now_ns();
            if (t >= end_ns) return false;
            const uint64_t rem_us = std::max<uint64_t>(1, (end_ns - t) / 1000ull);
            std::this_thread::sleep_for(std::chrono::microseconds(std::min<uint64_t>(rem_us, 200ull)));
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    return true;
#else
    if (word->load(std::memory_order_acquire) != expected) return true;
    const uint64_t end_ns = timeout_ns > 0 ? (now_ns() + timeout_ns) : 0ull;
    while (word->load(std::memory_order_acquire) == expected) {
        if (timeout_ns > 0 && now_ns() >= end_ns) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
#endif
}

void futex_wake_one(std::atomic<uint32_t>* word) {
#if defined(__linux__)
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(word),
                    FUTEX_WAKE, 1, nullptr, nullptr, 0);
#elif defined(_WIN32)
    HANDLE ev = static_cast<HANDLE>(lookup_wake_handle(word));
    if (ev != nullptr) ::SetEvent(ev);
#elif defined(__APPLE__)
    auto* sem = static_cast<sem_t*>(lookup_wake_handle(word));
    if (sem != nullptr) (void)::sem_post(sem);
#else
    (void)word;
#endif
}

void futex_wake_all(std::atomic<uint32_t>* word) {
#if defined(__linux__)
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(word),
                    FUTEX_WAKE, INT32_MAX, nullptr, nullptr, 0);
#elif defined(_WIN32)
    HANDLE ev = static_cast<HANDLE>(lookup_wake_handle(word));
    if (ev != nullptr) ::SetEvent(ev);
#elif defined(__APPLE__)
    auto* sem = static_cast<sem_t*>(lookup_wake_handle(word));
    if (sem != nullptr) (void)::sem_post(sem);
#else
    (void)word;
#endif
}

bool futex_wait_u64_low(std::atomic<uint64_t>* counter, uint64_t expected, uint64_t timeout_ns) {
    // Recheck the full 64-bit value before entering the kernel so a 32-bit wrap
    // cannot miss a change.
    if (counter->load(std::memory_order_acquire) != expected) return true;
    auto* low = reinterpret_cast<std::atomic<uint32_t>*>(counter);
    return futex_wait_word(low, static_cast<uint32_t>(expected & 0xffffffffu), timeout_ns);
}

void futex_wake_u64_low(std::atomic<uint64_t>* counter) {
    auto* low = reinterpret_cast<std::atomic<uint32_t>*>(counter);
    futex_wake_all(low);
}

bool normalize_shm_name(const std::string& raw, std::string& out, std::string& err) {
    if (raw.empty()) {
        err = "shared-memory name must not be empty";
        return false;
    }
    std::string s = raw[0] == '/' ? raw : ("/" + raw);
    if (s.size() < 2 || s.find('/', 1) != std::string::npos || s.find('\\') != std::string::npos) {
        err = "invalid shared-memory name (must not contain nested '/' or '\\'): " + raw;
        return false;
    }
#if defined(__APPLE__)
    if (s.size() > 30) {
        err = "shared-memory name exceeds macOS PSHMNAMLEN limit (30 chars): " + s;
        return false;
    }
#endif
    out = std::move(s);
    return true;
}

ShmSegment::~ShmSegment() { close(); }

ShmSegment::ShmSegment(ShmSegment&& other) noexcept
    : name_(std::move(other.name_)),
#if defined(_WIN32)
      map_handle_(other.map_handle_),
      doorbell_event_(other.doorbell_event_),
      slot_event_(other.slot_event_),
#else
      fd_(other.fd_),
#if defined(__APPLE__)
      doorbell_sem_(other.doorbell_sem_),
      slot_sem_(other.slot_sem_),
      doorbell_sem_name_(std::move(other.doorbell_sem_name_)),
      slot_sem_name_(std::move(other.slot_sem_name_)),
#endif
#endif
      base_(other.base_),
      size_(other.size_),
      owner_(other.owner_),
      plan_(other.plan_) {
#if defined(_WIN32)
    other.map_handle_ = nullptr;
    other.doorbell_event_ = nullptr;
    other.slot_event_ = nullptr;
#else
    other.fd_ = -1;
#if defined(__APPLE__)
    other.doorbell_sem_ = nullptr;
    other.slot_sem_ = nullptr;
#endif
#endif
    other.base_ = nullptr;
    other.size_ = 0;
    other.owner_ = false;
}

ShmSegment& ShmSegment::operator=(ShmSegment&& other) noexcept {
    if (this != &other) {
        close();
        name_ = std::move(other.name_);
#if defined(_WIN32)
        map_handle_ = other.map_handle_;
        doorbell_event_ = other.doorbell_event_;
        slot_event_ = other.slot_event_;
        other.map_handle_ = nullptr;
        other.doorbell_event_ = nullptr;
        other.slot_event_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#if defined(__APPLE__)
        doorbell_sem_ = other.doorbell_sem_;
        slot_sem_ = other.slot_sem_;
        doorbell_sem_name_ = std::move(other.doorbell_sem_name_);
        slot_sem_name_ = std::move(other.slot_sem_name_);
        other.doorbell_sem_ = nullptr;
        other.slot_sem_ = nullptr;
#endif
#endif
        base_ = other.base_;
        size_ = other.size_;
        owner_ = other.owner_;
        plan_ = other.plan_;
        other.base_ = nullptr;
        other.size_ = 0;
        other.owner_ = false;
    }
    return *this;
}

void ShmSegment::close() {
#if defined(_WIN32)
    if (base_ != nullptr) {
        unregister_wake_handles(base_);
        ::UnmapViewOfFile(base_);
        base_ = nullptr;
    }
    if (doorbell_event_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(doorbell_event_));
        doorbell_event_ = nullptr;
    }
    if (slot_event_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(slot_event_));
        slot_event_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
#else
    if (base_ != nullptr) {
#if defined(__APPLE__)
        unregister_wake_handles(base_);
#endif
        ::munmap(base_, size_);
        base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#if defined(__APPLE__)
    if (doorbell_sem_ != nullptr) {
        ::sem_close(static_cast<sem_t*>(doorbell_sem_));
        doorbell_sem_ = nullptr;
    }
    if (slot_sem_ != nullptr) {
        ::sem_close(static_cast<sem_t*>(slot_sem_));
        slot_sem_ = nullptr;
    }
    if (owner_) {
        if (!doorbell_sem_name_.empty()) ::sem_unlink(doorbell_sem_name_.c_str());
        if (!slot_sem_name_.empty()) ::sem_unlink(slot_sem_name_.c_str());
    }
    doorbell_sem_name_.clear();
    slot_sem_name_.clear();
#endif
    if (owner_ && !name_.empty()) {
        ::shm_unlink(name_.c_str());
    }
#endif
    name_.clear();
    size_ = 0;
    owner_ = false;
    plan_ = SegmentPlan{};
}

bool ShmSegment::create(const std::string& name, const wire::Geometry& geom_offer,
                        const std::vector<uint64_t>& blob_bytes, std::string& err) {
    close();
    std::string norm;
    if (!normalize_shm_name(name, norm, err)) return false;

    if (geom_offer.n_layers <= 0 || geom_offer.n_expert <= 0 ||
        geom_offer.k <= 0 || geom_offer.n_embd <= 0 ||
        geom_offer.max_tokens == 0 || geom_offer.max_entries == 0) {
        err = "ShmSegment::create: invalid geometry dimensions";
        return false;
    }
    if (blob_bytes.size() != size_t(geom_offer.n_layers)) {
        err = "ShmSegment::create: blob_bytes length != n_layers";
        return false;
    }

    wire::Geometry g = geom_offer;
    g.magic = wire::kMagic;
    g.protocol_version = wire::kProtocolVersion;
    g.header_bytes = sizeof(wire::Geometry);
    const SegmentPlan plan = compute_segment_plan(g);
    g.blob_bytes_offset = plan.blob_bytes_offset;
    g.segment_bytes = plan.total_bytes;

    void* addr = nullptr;
#if defined(_WIN32)
    const std::string map_name = win32_local_name("franken_shm_", norm);
    const DWORD hi = DWORD(plan.total_bytes >> 32);
    const DWORD lo = DWORD(plan.total_bytes & 0xffffffffull);
    HANDLE hmap = ::CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, hi, lo, map_name.c_str());
    if (hmap == nullptr) {
        err = "CreateFileMappingA(" + map_name + ") failed: " + win32_error_string(::GetLastError());
        return false;
    }
    addr = ::MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, size_t(plan.total_bytes));
    if (addr == nullptr) {
        err = "MapViewOfFile(" + map_name + ") failed: " + win32_error_string(::GetLastError());
        ::CloseHandle(hmap);
        return false;
    }
    const std::string db_name = win32_local_name("franken_db_", norm);
    const std::string sl_name = win32_local_name("franken_sl_", norm);
    HANDLE db_ev = ::CreateEventA(nullptr, FALSE, FALSE, db_name.c_str());
    HANDLE sl_ev = ::CreateEventA(nullptr, FALSE, FALSE, sl_name.c_str());
    if (db_ev == nullptr || sl_ev == nullptr) {
        err = "CreateEventA failed: " + win32_error_string(::GetLastError());
        if (db_ev != nullptr) ::CloseHandle(db_ev);
        if (sl_ev != nullptr) ::CloseHandle(sl_ev);
        ::UnmapViewOfFile(addr);
        ::CloseHandle(hmap);
        return false;
    }
    std::memset(addr, 0, size_t(plan.total_bytes));
    map_handle_ = hmap;
    doorbell_event_ = db_ev;
    slot_event_ = sl_ev;
    register_wake_handles(static_cast<uint8_t*>(addr), plan.total_bytes, db_ev, sl_ev);
#else
    // Clean any stale leftover segment with the same name before creating.
    ::shm_unlink(norm.c_str());

    const int fd = ::shm_open(norm.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
    if (fd < 0) {
        err = "shm_open(" + norm + ") failed: " + std::strerror(errno);
        return false;
    }
    // Ensure host primary and containerized agent (potentially different UIDs) can both map R/W.
    (void)::fchmod(fd, 0666);

    if (::ftruncate(fd, off_t(plan.total_bytes)) != 0) {
        err = "ftruncate(" + norm + ") failed: " + std::strerror(errno);
        ::close(fd);
        ::shm_unlink(norm.c_str());
        return false;
    }

    addr = ::mmap(nullptr, size_t(plan.total_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        err = "mmap(" + norm + ") failed: " + std::strerror(errno);
        ::close(fd);
        ::shm_unlink(norm.c_str());
        return false;
    }

    std::memset(addr, 0, size_t(plan.total_bytes));
    fd_ = fd;
#if defined(__APPLE__)
    doorbell_sem_name_ = mac_sem_name('d', norm);
    slot_sem_name_ = mac_sem_name('s', norm);
    ::sem_unlink(doorbell_sem_name_.c_str());
    ::sem_unlink(slot_sem_name_.c_str());
    sem_t* dsem = ::sem_open(doorbell_sem_name_.c_str(), O_CREAT, 0666, 0);
    sem_t* ssem = ::sem_open(slot_sem_name_.c_str(), O_CREAT, 0666, 0);
    doorbell_sem_ = (dsem != SEM_FAILED) ? static_cast<void*>(dsem) : nullptr;
    slot_sem_ = (ssem != SEM_FAILED) ? static_cast<void*>(ssem) : nullptr;
    register_wake_handles(static_cast<uint8_t*>(addr), plan.total_bytes, doorbell_sem_, slot_sem_);
#endif
#endif

    name_ = std::move(norm);
    base_ = static_cast<uint8_t*>(addr);
    size_ = plan.total_bytes;
    owner_ = true;
    plan_ = plan;

    wire::ControlBlock* cb = control();
    cb->geometry = g;
    cb->agent_state.value.store(uint32_t(wire::AgentState::Absent), std::memory_order_relaxed);
    cb->heartbeat.value.store(0, std::memory_order_relaxed);
    cb->residency_gen.value.store(0, std::memory_order_relaxed);
    cb->doorbell_seq.value.store(0, std::memory_order_relaxed);

    // Populate per-layer blob sizes in the variable area.
    std::memcpy(blob_bytes_table(), blob_bytes.data(), blob_bytes.size() * sizeof(uint64_t));

    // Pre-initialize descriptor slot arena offsets relative to each slot's header.
    const uint32_t ids_off = uint32_t(sizeof(wire::DescriptorHeader));
    const uint32_t kind_off = ids_off + uint32_t(g.max_entries * sizeof(int32_t));
    const uint32_t x_off = kind_off + uint32_t(g.max_entries * sizeof(int32_t));
    for (uint32_t s = 0; s < wire::kRingSlots; ++s) {
        wire::DescriptorHeader* dh = descriptor(s);
        dh->state.store(uint32_t(wire::SlotState::Empty), std::memory_order_relaxed);
        dh->payload_kind = uint32_t(wire::PayloadKind::ExpertRows);
        dh->seq = 0;
        dh->ids_offset = ids_off;
        dh->kind_offset = kind_off;
        dh->x_offset = x_off;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

bool ShmSegment::attach(const std::string& name, std::string& err) {
    close();
    std::string norm;
    if (!normalize_shm_name(name, norm, err)) return false;

    void* addr = nullptr;
    uint64_t mapped_bytes = 0;
#if defined(_WIN32)
    const std::string map_name = win32_local_name("franken_shm_", norm);
    HANDLE hmap = ::OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, map_name.c_str());
    if (hmap == nullptr) {
        err = "OpenFileMappingA(" + map_name + ") failed: " + win32_error_string(::GetLastError());
        return false;
    }
    addr = ::MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (addr == nullptr) {
        err = "MapViewOfFile(" + map_name + ") failed: " + win32_error_string(::GetLastError());
        ::CloseHandle(hmap);
        return false;
    }
    MEMORY_BASIC_INFORMATION mbi{};
    if (::VirtualQuery(addr, &mbi, sizeof(mbi)) == 0 || mbi.RegionSize < sizeof(wire::ControlBlock)) {
        err = "shm segment " + norm + " is too small for ControlBlock";
        ::UnmapViewOfFile(addr);
        ::CloseHandle(hmap);
        return false;
    }
    mapped_bytes = uint64_t(mbi.RegionSize);
    auto cleanup_attach = [&] {
        ::UnmapViewOfFile(addr);
        ::CloseHandle(hmap);
    };
#else
    const int fd = ::shm_open(norm.c_str(), O_RDWR, 0);
    if (fd < 0) {
        err = "shm_open(" + norm + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = "fstat(" + norm + ") failed: " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    if (uint64_t(st.st_size) < sizeof(wire::ControlBlock)) {
        err = "shm segment " + norm + " is too small for ControlBlock";
        ::close(fd);
        return false;
    }
    addr = ::mmap(nullptr, size_t(st.st_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        err = "mmap(" + norm + ") failed: " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    mapped_bytes = uint64_t(st.st_size);
    auto cleanup_attach = [&] {
        ::munmap(addr, size_t(st.st_size));
        ::close(fd);
    };
#endif

    const auto* cb = static_cast<const wire::ControlBlock*>(addr);
    std::atomic_thread_fence(std::memory_order_acquire);
    const wire::Geometry& g = cb->geometry;
    if (g.magic != wire::kMagic) {
        err = "shm segment " + norm + " has wrong magic (not a FrankenStrata segment)";
        cleanup_attach();
        return false;
    }
    if (g.protocol_version != wire::kProtocolVersion) {
        err = "shm segment " + norm + " protocol version mismatch: got " +
              std::to_string(g.protocol_version) + ", expected " +
              std::to_string(wire::kProtocolVersion);
        cleanup_attach();
        return false;
    }
    if (g.header_bytes != sizeof(wire::Geometry)) {
        err = "shm segment " + norm + " Geometry size mismatch";
        cleanup_attach();
        return false;
    }
    const SegmentPlan plan = compute_segment_plan(g);
    if (g.segment_bytes < plan.total_bytes || mapped_bytes < g.segment_bytes) {
        err = "shm segment " + norm + " truncated vs advertised segment_bytes";
        cleanup_attach();
        return false;
    }

#if defined(_WIN32)
    const std::string db_name = win32_local_name("franken_db_", norm);
    const std::string sl_name = win32_local_name("franken_sl_", norm);
    HANDLE db_ev = ::OpenEventA(EVENT_ALL_ACCESS, FALSE, db_name.c_str());
    if (db_ev == nullptr) db_ev = ::CreateEventA(nullptr, FALSE, FALSE, db_name.c_str());
    HANDLE sl_ev = ::OpenEventA(EVENT_ALL_ACCESS, FALSE, sl_name.c_str());
    if (sl_ev == nullptr) sl_ev = ::CreateEventA(nullptr, FALSE, FALSE, sl_name.c_str());
    map_handle_ = hmap;
    doorbell_event_ = db_ev;
    slot_event_ = sl_ev;
    register_wake_handles(static_cast<uint8_t*>(addr), g.segment_bytes, db_ev, sl_ev);
#else
    fd_ = fd;
#if defined(__APPLE__)
    doorbell_sem_name_ = mac_sem_name('d', norm);
    slot_sem_name_ = mac_sem_name('s', norm);
    sem_t* dsem = ::sem_open(doorbell_sem_name_.c_str(), 0);
    sem_t* ssem = ::sem_open(slot_sem_name_.c_str(), 0);
    doorbell_sem_ = (dsem != SEM_FAILED) ? static_cast<void*>(dsem) : nullptr;
    slot_sem_ = (ssem != SEM_FAILED) ? static_cast<void*>(ssem) : nullptr;
    register_wake_handles(static_cast<uint8_t*>(addr), g.segment_bytes, doorbell_sem_, slot_sem_);
#endif
#endif

    name_ = std::move(norm);
    base_ = static_cast<uint8_t*>(addr);
    size_ = g.segment_bytes;
    owner_ = false;
    plan_ = plan;
    return true;
}

void ShmSegment::write_error_text(const std::string& msg, uint64_t& out_offset, uint32_t& out_len) {
    const size_t n = std::min<size_t>(msg.size(), size_t(plan_.agent_error_bytes));
    if (n > 0) {
        std::memcpy(base_ + plan_.agent_error_offset, msg.data(), n);
    }
    out_offset = plan_.agent_error_offset;
    out_len = uint32_t(n);
}

std::string ShmSegment::read_error_text(uint64_t offset, uint32_t len) const {
    if (len == 0 || !var_range_ok(offset, len)) return {};
    return std::string(reinterpret_cast<const char*>(base_ + offset), size_t(len));
}

SlotWaitResult wait_slot_or_salvage(wire::DescriptorHeader* slot,
                                    uint64_t deadline_ns,
                                    uint32_t spin_us,
                                    const std::function<bool()>& is_dead) {
    const uint64_t start_ns = now_ns();
    const uint64_t spin_until_ns =
        std::min<uint64_t>(deadline_ns, start_ns + uint64_t(spin_us) * uint64_t(1000));

    auto try_salvage = [&](uint32_t cur) -> SlotWaitResult {
        while (cur == uint32_t(wire::SlotState::Published) ||
               cur == uint32_t(wire::SlotState::Claimed)) {
            if (slot->state.compare_exchange_strong(
                    cur, uint32_t(wire::SlotState::Salvaged),
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                futex_wake_all(&slot->state);
                return SlotWaitResult::Salvaged;
            }
        }
        return cur == uint32_t(wire::SlotState::Done) ? SlotWaitResult::Done
                                                      : SlotWaitResult::Salvaged;
    };

    // Bounded spin phase
    while (true) {
        const uint32_t st = slot->state.load(std::memory_order_acquire);
        if (st == uint32_t(wire::SlotState::Done)) return SlotWaitResult::Done;
        if (st == uint32_t(wire::SlotState::Salvaged)) return SlotWaitResult::Salvaged;
        if (is_dead && is_dead()) return try_salvage(st);
        const uint64_t t = now_ns();
        if (t >= deadline_ns) return try_salvage(st);
        if (t >= spin_until_ns) break;
        cpu_relax();
    }

    // Park phase on the slot's futex state word
    while (true) {
        const uint32_t st = slot->state.load(std::memory_order_acquire);
        if (st == uint32_t(wire::SlotState::Done)) return SlotWaitResult::Done;
        if (st == uint32_t(wire::SlotState::Salvaged)) return SlotWaitResult::Salvaged;
        if (is_dead && is_dead()) return try_salvage(st);
        const uint64_t t = now_ns();
        if (t >= deadline_ns) return try_salvage(st);
        // Bound each futex slice to <= 5 ms so heartbeat staleness is noticed promptly
        // even if the deadline is long.
        const uint64_t rem = deadline_ns - t;
        const uint64_t slice = std::min<uint64_t>(rem, 5000000ull);
        (void)futex_wait_word(&slot->state, st, slice);
    }
}

void wait_agent_wakeup(ShmSegment& seg,
                       uint64_t last_doorbell_seq,
                       uint32_t spin_us,
                       uint32_t park_slice_us,
                       const std::function<bool()>& should_stop) {
    wire::ControlBlock* cb = seg.control();
    auto* cring = seg.ctrl_ring();

    auto has_work = [&]() -> bool {
        if (cb->doorbell_seq.value.load(std::memory_order_acquire) != last_doorbell_seq) return true;
        if (!ring_empty(*cring)) return true;
        if (should_stop && should_stop()) return true;
        return false;
    };

    if (has_work()) return;

    const uint64_t spin_until_ns = now_ns() + uint64_t(spin_us) * 1000ull;
    while (now_ns() < spin_until_ns) {
        if (has_work()) return;
        cpu_relax();
    }

    while (!has_work()) {
        (void)futex_wait_u64_low(&cb->doorbell_seq.value, last_doorbell_seq,
                                 uint64_t(park_slice_us) * 1000ull);
    }
}

bool try_claim_slot(wire::DescriptorHeader* slot) {
    uint32_t expected = uint32_t(wire::SlotState::Published);
    return slot->state.compare_exchange_strong(
        expected, uint32_t(wire::SlotState::Claimed),
        std::memory_order_acq_rel, std::memory_order_acquire);
}

bool commit_slot_if_claimed(wire::DescriptorHeader* slot,
                            const std::function<void()>& write_rows) {
    if (slot->state.load(std::memory_order_acquire) != uint32_t(wire::SlotState::Claimed)) {
        return false;
    }
    if (write_rows) write_rows();
    uint32_t expected = uint32_t(wire::SlotState::Claimed);
    if (slot->state.compare_exchange_strong(
            expected, uint32_t(wire::SlotState::Done),
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        futex_wake_all(&slot->state);
        return true;
    }
    return false;
}

uint64_t fnv1a_init() { return 14695981039346656037ull; }

void fnv1a_update(uint64_t& h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
}

void fnv1a_u64(uint64_t& h, uint64_t v) { fnv1a_update(h, &v, sizeof(v)); }

bool pack_identity_matches(const wire::PackIdentity& a, const wire::PackIdentity& b) {
    return a.format == b.format &&
           a.experts_bin_size == b.experts_bin_size &&
           a.gguf_shard_list_hash == b.gguf_shard_list_hash;
}

bool compute_single_file_identity(const std::string& file_path,
                                  wire::PackIdentity& out,
                                  std::string& err) {
    out = wire::PackIdentity{};
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(file_path);
    if (!fs::is_regular_file(p, ec) || ec) {
        err = "compute_single_file_identity: not a regular file: " + file_path;
        return false;
    }
    const uint64_t sz = fs::file_size(p, ec);
    if (ec) {
        err = "compute_single_file_identity: cannot stat " + file_path;
        return false;
    }

    FileReader reader;
    if (!reader.open(file_path, err)) return false;

    constexpr size_t kWindow = 65536;
    uint64_t h = fnv1a_init();
    fnv1a_u64(h, uint64_t(wire::PackFormat::SingleFile));
    fnv1a_u64(h, sz);

    const size_t head_n = size_t(std::min<uint64_t>(sz, kWindow));
    std::vector<uint8_t> buf(kWindow);
    if (head_n > 0) {
        if (!reader.pread_exact(buf.data(), head_n, 0, err)) return false;
        fnv1a_update(h, buf.data(), head_n);
    }
    if (sz > kWindow) {
        const size_t tail_n = size_t(std::min<uint64_t>(sz - head_n, kWindow));
        const uint64_t tail_off = sz - uint64_t(tail_n);
        if (!reader.pread_exact(buf.data(), tail_n, tail_off, err)) return false;
        fnv1a_update(h, buf.data(), tail_n);
    }

    out.format = uint32_t(wire::PackFormat::SingleFile);
    out.experts_bin_size = sz;
    out.gguf_shard_list_hash = h;
    return true;
}

namespace {

// Exact round-to-nearest-even f32 -> fp16 bits (mirrors include/strata/kernels/f16_bits.hpp).
inline uint16_t f16_bits_rne(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    const int exp = int(rawexp) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return uint16_t(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        man |= 0x800000u;
        const uint32_t sh = uint32_t(14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint16_t h = uint16_t(sign | (uint32_t(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}

inline float clamp_half_finite(float v) {
    constexpr float kHalfMax = 65504.0f;
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(__SYCL_DEVICE_ONLY__)
__attribute__((target("avx2,f16c")))
void quantize_q8_1_rows_avx2(const float* x, int32_t n_blocks, uint8_t* dst) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_min = _mm256_set1_ps(-127.0f);
    const __m256 v_max = _mm256_set1_ps(127.0f);

    for (int32_t b = 0; b < n_blocks; ++b) {
        const float* src = x + size_t(b) * 32;
        const __m256 v0 = _mm256_loadu_ps(src);
        const __m256 v1 = _mm256_loadu_ps(src + 8);
        const __m256 v2 = _mm256_loadu_ps(src + 16);
        const __m256 v3 = _mm256_loadu_ps(src + 24);

        __m256 am = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
        __m128 am_lo = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        am_lo = _mm_max_ps(am_lo, _mm_movehl_ps(am_lo, am_lo));
        am_lo = _mm_max_ss(am_lo, _mm_shuffle_ps(am_lo, am_lo, 1));
        const float amax = _mm_cvtss_f32(am_lo);

        __m256 sm = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        __m128 sm_lo = _mm_add_ps(_mm256_castps256_ps128(sm), _mm256_extractf128_ps(sm, 1));
        sm_lo = _mm_add_ps(sm_lo, _mm_movehl_ps(sm_lo, sm_lo));
        sm_lo = _mm_add_ss(sm_lo, _mm_shuffle_ps(sm_lo, sm_lo, 1));
        const float sum = _mm_cvtss_f32(sm_lo);

        const float d = clamp_half_finite(amax / 127.0f);
        const float sf = clamp_half_finite(sum);
        const __m128 ds_f32 = _mm_set_ps(0.0f, 0.0f, sf, d);
        const __m128i ds_f16 = _mm_cvtps_ph(ds_f32, _MM_FROUND_TO_NEAREST_INT);
        const uint32_t ds_bits = uint32_t(_mm_cvtsi128_si32(ds_f16));

        uint8_t* out = dst + size_t(b) * wire::kQ8_1BlockBytes;
        std::memcpy(out, &ds_bits, 4);

        if (amax == 0.0f) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4), _mm256_setzero_si256());
            continue;
        }
        const __m256 inv_d = _mm256_set1_ps(1.0f / d);
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(v0, inv_d))));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(v1, inv_d))));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(v2, inv_d))));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(v3, inv_d))));

        // Pack 4 x 8 int32 -> 2 x 16 int16 -> 32 int8 preserving exact lane order.
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4), packed);
    }
}
#endif

}  // namespace

void quantize_q8_1_rows_host(const float* x, int32_t n_rows, int32_t n_cols, uint8_t* dst) {
    if (n_rows <= 0 || n_cols <= 0 || (n_cols & 31) != 0) return;
    const int32_t n_blocks = (n_rows * n_cols) / 32;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(__SYCL_DEVICE_ONLY__)
    static const bool has_avx2_f16c = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }();
    if (has_avx2_f16c) {
        quantize_q8_1_rows_avx2(x, n_blocks, dst);
        return;
    }
#endif
    for (int32_t b = 0; b < n_blocks; ++b) {
        const float* src = x + size_t(b) * 32;
        float amax = 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float xi = src[i];
            const float ax = std::fabs(xi);
            if (ax > amax) amax = ax;
            sum += xi;
        }
        const float d = clamp_half_finite(amax / 127.0f);
        const uint16_t d16 = f16_bits_rne(d);
        const uint16_t s16 = f16_bits_rne(clamp_half_finite(sum));
        uint8_t* out = dst + size_t(b) * wire::kQ8_1BlockBytes;
        std::memcpy(out, &d16, 2);
        std::memcpy(out + 2, &s16, 2);
        auto* qs = reinterpret_cast<int8_t*>(out + 4);
        if (amax == 0.0f) {
            std::memset(qs, 0, 32);
        } else {
            for (int i = 0; i < 32; ++i) {
                const float q = std::roundf(src[i] / d);
                qs[i] = int8_t(q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
            }
        }
    }
}

}  // namespace ipc
}  // namespace franken
