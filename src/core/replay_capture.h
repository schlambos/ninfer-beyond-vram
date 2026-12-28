#pragma once

// Observational binary sidecar for Hy4.1 item-5 exact replay capture.
// No model, route, arithmetic, or policy state is changed by this writer. Files are exclusive-create;
// partial files are preserved and marked failed rather than unlinked or overwritten.

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace ninfer::replay_capture {

enum RecordType : std::uint32_t {
    kFooter = 0,
    kPrime = 1,
    kCapacity = 2,
    kRing = 3,
    kNvmeSubmit = 4,
    kNvmeComplete = 5,
    kNvmeJoin = 6,
    kGpuQueue = 7,
    kGpuReady = 8,
    kGpuUse = 9,
    kHostEvent = 10,
    kVramEvent = 11,
    kCallBegin = 12,
    kCallEnd = 13,
    kShrink = 14,
    kGrow = 15,
    kSweepPlan = 16,
    kChunk = 17,
    kHostSnapshot = 18,
    kTierSnapshot = 19,
    kNote = 20,
    kTierEvent = 21,
};

enum FieldKind : std::uint8_t { kU64 = 1, kI64 = 2, kF64 = 3, kString = 4, kBytes = 5, kBool = 6 };

struct Field {
    std::string name;
    FieldKind kind = kU64;
    std::uint64_t u64 = 0;
    std::int64_t i64 = 0;
    double f64 = 0;
    std::string text;
    std::vector<std::uint8_t> bytes;

    static Field U(std::string name, std::uint64_t value) {
        Field f; f.name = std::move(name); f.kind = kU64; f.u64 = value; return f;
    }
    static Field I(std::string name, std::int64_t value) {
        Field f; f.name = std::move(name); f.kind = kI64; f.i64 = value; return f;
    }
    static Field F(std::string name, double value) {
        Field f; f.name = std::move(name); f.kind = kF64; f.f64 = value; return f;
    }
    static Field S(std::string name, std::string value) {
        Field f; f.name = std::move(name); f.kind = kString; f.text = std::move(value); return f;
    }
    static Field B(std::string name, std::vector<std::uint8_t> value) {
        Field f; f.name = std::move(name); f.kind = kBytes; f.bytes = std::move(value); return f;
    }
    static Field B(std::string name, const void* data, std::size_t bytes) {
        Field f; f.name = std::move(name); f.kind = kBytes;
        const auto* p = static_cast<const std::uint8_t*>(data);
        if (p && bytes) f.bytes.assign(p, p + bytes);
        return f;
    }
    static Field Bool(std::string name, bool value) {
        Field f; f.name = std::move(name); f.kind = kBool; f.u64 = value ? 1 : 0; return f;
    }
};

class Writer {
public:
    Writer(const std::string& path, std::uint32_t layers, std::uint32_t experts,
           std::uint32_t pools, std::uint32_t top_k) {
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (fd_ < 0) {
            throw std::runtime_error("replay capture exclusive create failed for " + path +
                                     ": " + std::strerror(errno));
        }
        std::vector<std::uint8_t> header(64, 0);
        std::memcpy(header.data(), "H41RCAP1", 8);
        put32(header, 8, 1);
        put32(header, 12, 64);
        put64(header, 16, now_ns());
        put32(header, 24, static_cast<std::uint32_t>(::getpid()));
        put16(header, 28, static_cast<std::uint16_t>(layers));
        put16(header, 30, static_cast<std::uint16_t>(experts));
        put16(header, 32, static_cast<std::uint16_t>(pools));
        put16(header, 34, static_cast<std::uint16_t>(top_k));
        if (!write_all(header.data(), header.size())) {
            throw std::runtime_error("replay capture header write failed for " + path);
        }
    }

    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    ~Writer() {
        Writer* expected = this;
        current_.compare_exchange_strong(expected, nullptr);
        close();
    }

    static std::uint64_t now_ns() noexcept {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    void set_context(std::uint32_t call_id, std::uint32_t layer, std::uint64_t aux) noexcept {
        context_call_.store(call_id, std::memory_order_relaxed);
        context_layer_.store(layer, std::memory_order_relaxed);
        context_aux_.store(aux, std::memory_order_relaxed);
    }
    std::uint32_t context_call() const noexcept { return context_call_.load(std::memory_order_relaxed); }
    std::uint32_t context_layer() const noexcept { return context_layer_.load(std::memory_order_relaxed); }
    std::uint64_t context_aux() const noexcept { return context_aux_.load(std::memory_order_relaxed); }

    static std::shared_ptr<Writer> activate(const std::string& path, std::uint32_t layers,
                                            std::uint32_t experts, std::uint32_t pools,
                                            std::uint32_t top_k) {
        auto writer = std::shared_ptr<Writer>(new Writer(path, layers, experts, pools, top_k));
        Writer* expected = nullptr;
        if (!current_.compare_exchange_strong(expected, writer.get())) {
            throw std::runtime_error("replay capture is already active");
        }
        return writer;
    }

    static void deactivate(const std::shared_ptr<Writer>& writer) noexcept {
        if (!writer) { return; }
        writer->close();
        Writer* expected = writer.get();
        current_.compare_exchange_strong(expected, nullptr);
    }

    void event(std::uint32_t type, std::uint32_t call_id, std::uint32_t layer, std::uint64_t aux,
               std::initializer_list<Field> fields) noexcept {
        const std::uint64_t host_ns = now_ns();
        std::lock_guard lock(mu_);
        if (fd_ < 0 || closed_ || failed_) { return; }
        try {
            std::vector<std::uint8_t> payload;
            put32(payload, static_cast<std::uint32_t>(fields.size()));
            for (const auto& field : fields) {
                if (field.name.size() > 65535) { throw std::runtime_error("field name too long"); }
                put16(payload, static_cast<std::uint16_t>(field.name.size()));
                payload.push_back(static_cast<std::uint8_t>(field.kind));
                payload.push_back(0);
                const std::size_t length_at = payload.size();
                put32(payload, 0);
                payload.insert(payload.end(), field.name.begin(), field.name.end());
                std::uint32_t data_bytes = 0;
                switch (field.kind) {
                    case kU64: put64(payload, field.u64); data_bytes = 8; break;
                    case kI64: put64(payload, static_cast<std::uint64_t>(field.i64)); data_bytes = 8; break;
                    case kF64: {
                        std::uint64_t bits = 0;
                        static_assert(sizeof(bits) == sizeof(field.f64));
                        std::memcpy(&bits, &field.f64, sizeof(bits));
                        put64(payload, bits);
                        data_bytes = 8;
                        break;
                    }
                    case kBool: put64(payload, field.u64 ? 1 : 0); data_bytes = 8; break;
                    case kString:
                        data_bytes = static_cast<std::uint32_t>(field.text.size());
                        payload.insert(payload.end(), field.text.begin(), field.text.end());
                        break;
                    case kBytes:
                        data_bytes = static_cast<std::uint32_t>(field.bytes.size());
                        payload.insert(payload.end(), field.bytes.begin(), field.bytes.end());
                        break;
                }
                put32(payload, length_at, data_bytes);
            }
            if (payload.size() > (64ULL << 20)) { throw std::runtime_error("record too large"); }
            std::vector<std::uint8_t> record(48, 0);
            put32(record, 0, type);
            put32(record, 4, static_cast<std::uint32_t>(payload.size()));
            put64(record, 8, ++sequence_);
            put64(record, 16, host_ns);
            put32(record, 24, call_id);
            put32(record, 28, layer);
            put64(record, 40, aux);
            record.insert(record.end(), payload.begin(), payload.end());
            if (!write_all(record.data(), record.size())) {
                throw std::runtime_error("record write failed");
            }
        } catch (const std::exception& e) {
            failed_ = true;
            std::fprintf(stderr, "replay capture write failure: %s\n", e.what());
        }
    }

    void close() noexcept {
        std::lock_guard lock(mu_);
        if (fd_ < 0 || closed_) { return; }
        closed_ = true;
        if (!failed_) {
            try {
                std::vector<std::uint8_t> payload;
                put32(payload, 2);
                put16(payload, 6);
                payload.push_back(kBool);
                payload.push_back(0);
                put32(payload, 8);
                const char name[] = "closed";
                payload.insert(payload.end(), name, name + 6);
                put64(payload, 1);
                put16(payload, 7);
                payload.push_back(kU64);
                payload.push_back(0);
                put32(payload, 8);
                const char records[] = "records";
                payload.insert(payload.end(), records, records + 7);
                put64(payload, sequence_);
                std::vector<std::uint8_t> record(48, 0);
                put32(record, 0, kFooter);
                put32(record, 4, static_cast<std::uint32_t>(payload.size()));
                put64(record, 8, sequence_ + 1);
                put64(record, 16, now_ns());
                record.insert(record.end(), payload.begin(), payload.end());
                if (!write_all(record.data(), record.size())) { failed_ = true; }
            } catch (...) { failed_ = true; }
        }
        if (::fsync(fd_) != 0) { failed_ = true; }
        if (::close(fd_) != 0) { failed_ = true; }
        fd_ = -1;
    }

    bool good() const noexcept {
        std::lock_guard lock(mu_);
        return !failed_;
    }

    std::uint64_t sequence() const noexcept {
        std::lock_guard lock(mu_);
        return sequence_;
    }

    static inline std::atomic<Writer*> current_{nullptr};

private:
    static void put16(std::vector<std::uint8_t>& out, std::uint16_t v) {
        out.push_back(static_cast<std::uint8_t>(v));
        out.push_back(static_cast<std::uint8_t>(v >> 8));
    }
    static void put32(std::vector<std::uint8_t>& out, std::uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
    }
    static void put64(std::vector<std::uint8_t>& out, std::uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
    }
    static void put16(std::vector<std::uint8_t>& out, std::size_t at, std::uint16_t v) {
        out.at(at) = static_cast<std::uint8_t>(v);
        out.at(at + 1) = static_cast<std::uint8_t>(v >> 8);
    }
    static void put32(std::vector<std::uint8_t>& out, std::size_t at, std::uint32_t v) {
        for (int i = 0; i < 4; ++i) out.at(at + i) = static_cast<std::uint8_t>(v >> (8 * i));
    }
    static void put64(std::vector<std::uint8_t>& out, std::size_t at, std::uint64_t v) {
        for (int i = 0; i < 8; ++i) out.at(at + i) = static_cast<std::uint8_t>(v >> (8 * i));
    }

    bool write_all(const std::uint8_t* data, std::size_t bytes) noexcept {
        while (bytes) {
            const ssize_t n = ::write(fd_, data, bytes);
            if (n < 0) {
                if (errno == EINTR) { continue; }
                return false;
            }
            if (n == 0) { return false; }
            data += n;
            bytes -= static_cast<std::size_t>(n);
        }
        return true;
    }

    int fd_ = -1;
    bool closed_ = false;
    bool failed_ = false;
    std::uint64_t sequence_ = 0;
    std::atomic<std::uint32_t> context_call_{0}, context_layer_{0};
    std::atomic<std::uint64_t> context_aux_{0};
    mutable std::mutex mu_;
};

} // namespace ninfer::replay_capture
