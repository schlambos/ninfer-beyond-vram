// AW1 Glimmer M3: full census of the Q4_K blocks of the pinned target GGUF, for the lossless FFN
// execution format (track A). Multi-threaded over tensors.
//
// For every tensor class it reports, over ALL blocks (not a sample):
//   - how many blocks are "uniform": the eight unpacked 6-bit scale integers equal one another and
//     the eight minimum integers likewise (scale need not equal minimum);
//   - the exactness of the 132-byte native-fractional form: A = d*sc and B = dmin*m exactly FP16,
//     and -B/A exactly FP16;
//   - the number of distinct full 16-byte headers and of distinct (d_hi, dmin_hi, sc, m) tuples,
//     which bounds a 16-bit tuple index for the reversible split-header 132-byte candidate;
//   - the code marginal entropy and the entropy conditioned on the rounded zero point.
//
// Usage: q4k_census <gguf> [--json out.json] [--only substr] [--threads N]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct Reader {
    const std::uint8_t* p = nullptr;
    std::size_t n = 0, at = 0;
    void need(std::size_t bytes) const {
        if (at + bytes > n) { std::fprintf(stderr, "gguf: truncated at %zu\n", at); std::exit(2); }
    }
    template <typename T> T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    std::string str() {
        const std::uint64_t len = get<std::uint64_t>();
        need(len);
        std::string s(reinterpret_cast<const char*>(p + at), std::size_t(len));
        at += len;
        return s;
    }
    void skip_value(std::uint32_t type);
};

enum : std::uint32_t {
    T_U8 = 0, T_I8 = 1, T_U16 = 2, T_I16 = 3, T_U32 = 4, T_I32 = 5, T_F32 = 6, T_BOOL = 7,
    T_STRING = 8, T_ARRAY = 9, T_U64 = 10, T_I64 = 11, T_F64 = 12,
};

void Reader::skip_value(std::uint32_t type) {
    switch (type) {
    case T_U8: case T_I8: case T_BOOL: at += 1; break;
    case T_U16: case T_I16: at += 2; break;
    case T_U32: case T_I32: case T_F32: at += 4; break;
    case T_U64: case T_I64: case T_F64: at += 8; break;
    case T_STRING: (void)str(); break;
    case T_ARRAY: {
        const std::uint32_t inner = get<std::uint32_t>();
        const std::uint64_t count = get<std::uint64_t>();
        if (inner == T_STRING) {
            for (std::uint64_t i = 0; i < count; ++i) { (void)str(); }
        } else if (inner == T_ARRAY) {
            for (std::uint64_t i = 0; i < count; ++i) { skip_value(inner); }
        } else {
            static const std::size_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            at += std::size_t(count) * sizes[inner];
        }
        break;
    }
    default: std::fprintf(stderr, "gguf: unknown value type %u\n", type); std::exit(2);
    }
    need(0);
}

struct Tensor {
    std::string name;
    std::uint64_t dims[4] = {1, 1, 1, 1};
    std::uint32_t ndims = 0;
    std::uint32_t type = 0;
    std::uint64_t offset = 0;
    std::uint64_t elements = 0;
};

constexpr std::uint32_t kQ4_K = 12;
constexpr std::size_t kBlock = 144;

inline void unpack(const std::uint8_t* b, int sc[8], int m[8]) {
    const std::uint32_t u0 = std::uint32_t(b[4]) | std::uint32_t(b[5]) << 8 |
                             std::uint32_t(b[6]) << 16 | std::uint32_t(b[7]) << 24;
    const std::uint32_t u1 = std::uint32_t(b[8]) | std::uint32_t(b[9]) << 8 |
                             std::uint32_t(b[10]) << 16 | std::uint32_t(b[11]) << 24;
    const std::uint32_t u2 = std::uint32_t(b[12]) | std::uint32_t(b[13]) << 8 |
                             std::uint32_t(b[14]) << 16 | std::uint32_t(b[15]) << 24;
    const std::uint32_t low6 = 0x3F3F3F3FU, nib = 0x0F0F0F0FU, top2 = 0x03030303U;
    const std::uint32_t sc_lo = u0 & low6, sc_hi = (u2 & nib) | (((u0 >> 6) & top2) << 4);
    const std::uint32_t m_lo = u1 & low6, m_hi = ((u2 >> 4) & nib) | (((u1 >> 6) & top2) << 4);
    for (int i = 0; i < 4; ++i) {
        sc[i]     = int((sc_lo >> (8 * i)) & 0xFFU);
        sc[i + 4] = int((sc_hi >> (8 * i)) & 0xFFU);
        m[i]      = int((m_lo >> (8 * i)) & 0xFFU);
        m[i + 4]  = int((m_hi >> (8 * i)) & 0xFFU);
    }
}

inline float half(std::uint16_t bits) {
    const std::uint32_t sign = std::uint32_t(bits >> 15) << 31;
    std::uint32_t exp        = (bits >> 10) & 0x1FU;
    std::uint32_t man        = bits & 0x3FFU;
    std::uint32_t out;
    if (exp == 0) {
        if (man == 0) { out = sign; }
        else {
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400U) == 0);
            man &= 0x3FFU;
            out = sign | (std::uint32_t(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (man << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline std::uint16_t to_half(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    std::int32_t exp         = std::int32_t((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t man        = bits & 0x7FFFFFU;
    if (((bits >> 23) & 0xFFU) == 0xFFU) { return std::uint16_t(sign | 0x7C00U | (man ? 0x200U : 0U)); }
    if (exp >= 31) { return std::uint16_t(sign | 0x7C00U); }
    if (exp <= 0) {
        if (exp < -10) { return std::uint16_t(sign); }
        man |= 0x800000U;
        const std::uint32_t shift = std::uint32_t(14 - exp);
        std::uint32_t h           = man >> shift;
        if ((man >> (shift - 1)) & 1U) {
            if ((man & ((1U << (shift - 1)) - 1U)) || (h & 1U)) { ++h; }
        }
        return std::uint16_t(sign | h);
    }
    std::uint32_t h = (std::uint32_t(exp) << 10) | (man >> 13);
    if ((man >> 12) & 1U) {
        if ((man & 0xFFFU) || (h & 1U)) { ++h; }
    }
    return std::uint16_t(sign | h);
}

inline bool exactly_half(float f) {
    if (!std::isfinite(f)) { return false; }
    return half(to_half(f)) == f;
}

// A fixed open-addressing set of 64-bit hashes: the distinct count of up to 2^28 values.
class HashSet {
public:
    explicit HashSet(std::size_t bits) : mask_((std::size_t(1) << bits) - 1), slots_(mask_ + 1, 0) {}
    // Returns true when the value was new.
    bool insert(std::uint64_t v) {
        if (v == 0) { v = 1; }
        std::size_t i = std::size_t(v) & mask_;
        for (;;) {
            std::uint64_t& slot = slots_[i];
            if (slot == 0) { slot = v; return true; }
            if (slot == v) { return false; }
            i = (i + 1) & mask_;
        }
    }
    std::size_t size() const {
        std::size_t n = 0;
        for (std::uint64_t v : slots_) { n += v != 0 ? 1 : 0; }
        return n;
    }
private:
    std::size_t mask_;
    std::vector<std::uint64_t> slots_;
};

struct Tally {
    std::uint64_t blocks = 0;
    std::uint64_t uniform_sc = 0, uniform_m = 0, uniform_both = 0;
    std::uint64_t a_half = 0, b_half = 0, ab_half = 0, native_frac = 0;
    std::uint64_t exception_count = 0;
    std::uint64_t first_exceptions[8] = {0};
    std::uint64_t scale_zero = 0, min_zero = 0;
    std::uint64_t code_hist[16] = {0};
    std::uint64_t code_hist_zp[64][16] = {};
    std::uint64_t code_total = 0, code_total_zp = 0;
    std::unordered_map<std::uint32_t, std::uint32_t> tuples;
};

struct Class {
    std::string name;
    std::uint64_t tensors = 0;
    Tally t;
    std::mutex mu;
};

double entropy(const std::uint64_t* hist, std::uint64_t total) {
    if (total == 0) { return 0.0; }
    double h = 0;
    for (int i = 0; i < 16; ++i) {
        if (hist[i] == 0) { continue; }
        const double p = double(hist[i]) / double(total);
        h -= p * std::log2(p);
    }
    return h;
}

std::string class_of(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) { return name; }
    const std::size_t second = name.find('.', 4);
    if (second == std::string::npos) { return name; }
    const std::size_t third = name.find('.', second + 1);
    return name.substr(second + 1,
                       (third == std::string::npos ? name.size() : third) - second - 1);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <gguf> [--json out] [--only substr] [--threads N]\n", argv[0]); return 2; }
    const char* path = argv[1];
    const char* json = nullptr;
    std::string only;
    unsigned threads = 16;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) { json = argv[++i]; }
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) { only = argv[++i]; }
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) { threads = unsigned(std::stoul(argv[++i])); }
    }
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { std::perror("open"); return 2; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { std::perror("fstat"); return 2; }
    const std::size_t size = std::size_t(st.st_size);
    auto* base = static_cast<const std::uint8_t*>(
        mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    if (base == MAP_FAILED) { std::perror("mmap"); return 2; }

    Reader r{base, size, 0};
    if (r.get<std::uint32_t>() != 0x46554747U) { std::fprintf(stderr, "not a GGUF\n"); return 2; }
    const std::uint32_t version   = r.get<std::uint32_t>();
    const std::uint64_t n_tensors = r.get<std::uint64_t>();
    const std::uint64_t n_kv      = r.get<std::uint64_t>();
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        (void)r.str();
        r.skip_value(r.get<std::uint32_t>());
    }
    std::vector<Tensor> tensors(n_tensors);
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        Tensor& t  = tensors[i];
        t.name     = r.str();
        t.ndims    = r.get<std::uint32_t>();
        t.elements = 1;
        for (std::uint32_t d = 0; d < t.ndims; ++d) {
            t.dims[d] = r.get<std::uint64_t>();
            t.elements *= t.dims[d];
        }
        t.type   = r.get<std::uint32_t>();
        t.offset = r.get<std::uint64_t>();
    }
    const std::uint64_t data_at = (r.at + 31) / 32 * 32;
    std::printf("gguf version %u, %llu tensors, %llu kv, data at %llu, size %zu\n", version,
                static_cast<unsigned long long>(n_tensors), static_cast<unsigned long long>(n_kv),
                static_cast<unsigned long long>(data_at), size);
    std::fflush(stdout);

    std::map<std::string, Class*> classes;
    std::map<std::uint32_t, std::uint64_t> type_blocks;
    std::uint64_t total_q4k_blocks = 0;
    std::vector<const Tensor*> work;
    for (const Tensor& t : tensors) {
        if (t.type != kQ4_K) {
            type_blocks[t.type] += t.elements / 256;
            continue;
        }
        const std::string cls = class_of(t.name);
        Class*& c = classes[cls];
        if (c == nullptr) { c = new Class{cls, 0, Tally{}, {}}; }
        c->tensors += 1;
        total_q4k_blocks += t.elements / 256;
        if (!only.empty() && t.name.find(only) == std::string::npos) { continue; }
        work.push_back(&t);
    }
    std::printf("Q4_K classes:");
    for (auto& [name, c] : classes) {
        std::printf(" %s(%llu tensors, %llu MiB)", name.c_str(),
                    static_cast<unsigned long long>(c->tensors),
                    static_cast<unsigned long long>(c->t.blocks ? c->t.blocks : 0));
    }
    std::printf("\nscanning %zu tensors on %u threads\n", work.size(), threads);
    std::fflush(stdout);

    // Distinct full headers, one global set (a 64-bit hash of the 16 header bytes).
    HashSet header_set(28);
    std::mutex header_mu;
    std::atomic<std::size_t> next{0};
    std::atomic<std::uint64_t> done_blocks{0};
    std::vector<std::thread> pool;
    for (unsigned w = 0; w < threads; ++w) {
        pool.emplace_back([&] {
            for (;;) {
                const std::size_t i = next.fetch_add(1);
                if (i >= work.size()) { return; }
                const Tensor& t = *work[i];
                const std::uint64_t blocks = t.elements / 256;
                const std::uint8_t* p = base + data_at + t.offset;
                if (data_at + t.offset + blocks * kBlock > size) {
                    std::fprintf(stderr, "tensor %s past the end\n", t.name.c_str());
                    std::exit(2);
                }
                Class* c = classes[class_of(t.name)];
                Tally local;
                std::vector<std::uint64_t> headers;
                headers.reserve(blocks);
                for (std::uint64_t b = 0; b < blocks; ++b) {
                    const std::uint8_t* blk = p + b * kBlock;
                    int sc[8], m[8];
                    unpack(blk, sc, m);
                    bool usc = true, um = true;
                    for (int k = 1; k < 8; ++k) {
                        if (sc[k] != sc[0]) { usc = false; }
                        if (m[k] != m[0]) { um = false; }
                    }
                    local.uniform_sc += usc ? 1 : 0;
                    local.uniform_m += um ? 1 : 0;
                    const bool both = usc && um;
                    local.uniform_both += both ? 1 : 0;
                    if (!both) {
                        if (local.exception_count < 8) { local.first_exceptions[local.exception_count] = b; }
                        local.exception_count += 1;
                    }
                    std::uint64_t k0 = 0, k1 = 0;
                    std::memcpy(&k0, blk, 8);
                    std::memcpy(&k1, blk + 8, 8);
                    headers.push_back((k0 * 0x9E3779B97F4A7C15ULL) ^ (k1 + 0x7F4A7C15ULL));
                    if (both) {
                        const float d    = half(std::uint16_t(blk[0] | blk[1] << 8));
                        const float dmin = half(std::uint16_t(blk[2] | blk[3] << 8));
                        const float A = d * float(sc[0]);
                        const float B = dmin * float(m[0]);
                        const bool ah = exactly_half(A), bh = exactly_half(B);
                        local.a_half += ah ? 1 : 0;
                        local.b_half += bh ? 1 : 0;
                        local.ab_half += (ah && bh) ? 1 : 0;
                        local.native_frac += (ah && exactly_half(-B / A)) ? 1 : 0;
                        ++local.tuples[std::uint32_t(blk[1]) << 24 | std::uint32_t(blk[3]) << 16 |
                                       std::uint32_t(sc[0]) << 8 | std::uint32_t(m[0])];
                        if (sc[0] == 0) { local.scale_zero += 1; }
                        if (m[0] == 0) { local.min_zero += 1; }
                        if (b % 7 == 0) {   // a strided code sample of the uniform blocks
                            const std::uint8_t* qs = blk + 16;
                            const int zp = int(std::lround(-B / A));
                            const int zpc = std::clamp(zp, -32, 31) + 32;
                            for (int j = 0; j < 128; ++j) {
                                const int lo = qs[j] & 15, hi = qs[j] >> 4;
                                ++local.code_hist[lo];
                                ++local.code_hist[hi];
                                ++local.code_hist_zp[zpc][lo];
                                ++local.code_hist_zp[zpc][hi];
                                local.code_total += 2;
                                local.code_total_zp += 2;
                            }
                        }
                    }
                }
                {
                    std::lock_guard lock(header_mu);
                    for (std::uint64_t h : headers) { header_set.insert(h); }
                }
                {
                    std::lock_guard lock(c->mu);
                    Tally& g = c->t;
                    g.blocks += blocks;
                    g.uniform_sc += local.uniform_sc;
                    g.uniform_m += local.uniform_m;
                    g.uniform_both += local.uniform_both;
                    g.exception_count += local.exception_count;
                    for (int k = 0; k < 8; ++k) {
                        if (g.exception_count == local.exception_count && g.first_exceptions[k] == 0) {
                            g.first_exceptions[k] = local.first_exceptions[k];
                        }
                    }
                    g.a_half += local.a_half;
                    g.b_half += local.b_half;
                    g.ab_half += local.ab_half;
                    g.native_frac += local.native_frac;
                    g.scale_zero += local.scale_zero;
                    g.min_zero += local.min_zero;
                    g.code_total += local.code_total;
                    g.code_total_zp += local.code_total_zp;
                    for (int k = 0; k < 16; ++k) { g.code_hist[k] += local.code_hist[k]; }
                    for (int z = 0; z < 64; ++z) {
                        for (int k = 0; k < 16; ++k) { g.code_hist_zp[z][k] += local.code_hist_zp[z][k]; }
                    }
                    for (const auto& [tuple, count] : local.tuples) { g.tuples[tuple] += count; }
                }
                const std::uint64_t total = done_blocks.fetch_add(blocks) + blocks;
                if (total % (1ULL << 24) < blocks) {
                    std::fprintf(stderr, "  ... %llu blocks\n", static_cast<unsigned long long>(total));
                }
            }
        });
    }
    for (auto& th : pool) { th.join(); }

    std::printf("\n%-14s %7s %12s %12s %12s %12s %12s %10s %10s %10s %10s\n", "class", "tensors",
                "blocks", "MiB", "unif_sc", "unif_m", "unif_both", "exc", "A_half", "AB_half",
                "frac132");
    for (auto& [name, c] : classes) {
        const Tally& g = c->t;
        std::printf("%-14s %7llu %12llu %12.2f %12llu %12llu %12llu %10llu %10llu %10llu %10llu\n",
                    name.c_str(), static_cast<unsigned long long>(c->tensors),
                    static_cast<unsigned long long>(g.blocks), double(g.blocks * kBlock) / 1048576.0,
                    static_cast<unsigned long long>(g.uniform_sc),
                    static_cast<unsigned long long>(g.uniform_m),
                    static_cast<unsigned long long>(g.uniform_both),
                    static_cast<unsigned long long>(g.exception_count),
                    static_cast<unsigned long long>(g.a_half),
                    static_cast<unsigned long long>(g.ab_half),
                    static_cast<unsigned long long>(g.native_frac));
    }
    std::printf("\n");
    for (auto& [name, c] : classes) {
        const Tally& g = c->t;
        double h = 0;
        for (int z = 0; z < 64; ++z) {
            std::uint64_t tot = 0;
            for (int k = 0; k < 16; ++k) { tot += g.code_hist_zp[z][k]; }
            if (tot == 0) { continue; }
            h += double(tot) / double(g.code_total_zp) * entropy(g.code_hist_zp[z], tot);
        }
        std::printf("%-14s tuples %zu (%.1f index bits), code entropy %.4f bits, |zp<=63| conditional "
                    "%.4f bits over %llu codes, scale==0 %llu, min==0 %llu\n",
                    name.c_str(), g.tuples.size(),
                    g.tuples.empty() ? 0.0 : std::log2(double(g.tuples.size())),
                    entropy(g.code_hist, g.code_total), h,
                    static_cast<unsigned long long>(g.code_total),
                    static_cast<unsigned long long>(g.scale_zero),
                    static_cast<unsigned long long>(g.min_zero));
    }
    std::printf("\ndistinct full 16-byte headers over every scanned Q4_K block: %zu\n",
                header_set.size());
    std::printf("total Q4_K blocks in the file: %llu\n",
                static_cast<unsigned long long>(total_q4k_blocks));
    std::printf("other block types:");
    for (auto& [type, blocks] : type_blocks) {
        std::printf(" type%u=%llu", type, static_cast<unsigned long long>(blocks));
    }
    std::printf("\n");

    if (json != nullptr) {
        FILE* f = std::fopen(json, "w");
        if (f != nullptr) {
            std::fprintf(f, "{\n  \"file\": \"%s\",\n  \"distinct_headers\": %zu,\n  \"classes\": {\n",
                         path, header_set.size());
            bool first = true;
            for (auto& [name, c] : classes) {
                const Tally& g = c->t;
                double h = 0;
                for (int z = 0; z < 64; ++z) {
                    std::uint64_t tot = 0;
                    for (int k = 0; k < 16; ++k) { tot += g.code_hist_zp[z][k]; }
                    if (tot == 0) { continue; }
                    h += double(tot) / double(g.code_total_zp) * entropy(g.code_hist_zp[z], tot);
                }
                std::fprintf(f,
                             "%s    \"%s\": {\"tensors\": %llu, \"blocks\": %llu, \"bytes\": %llu, "
                             "\"uniform_sc\": %llu, \"uniform_m\": %llu, \"uniform_both\": %llu, "
                             "\"exceptions\": %llu, \"a_half\": %llu, \"b_half\": %llu, "
                             "\"ab_half\": %llu, \"native_frac_132\": %llu, \"distinct_tuples\": %zu, "
                             "\"code_entropy\": %.6f, \"code_entropy_zp\": %.6f, \"codes\": %llu}",
                             first ? "" : ",\n", name.c_str(),
                             static_cast<unsigned long long>(c->tensors),
                             static_cast<unsigned long long>(g.blocks),
                             static_cast<unsigned long long>(g.blocks * kBlock),
                             static_cast<unsigned long long>(g.uniform_sc),
                             static_cast<unsigned long long>(g.uniform_m),
                             static_cast<unsigned long long>(g.uniform_both),
                             static_cast<unsigned long long>(g.exception_count),
                             static_cast<unsigned long long>(g.a_half),
                             static_cast<unsigned long long>(g.b_half),
                             static_cast<unsigned long long>(g.ab_half),
                             static_cast<unsigned long long>(g.native_frac), g.tuples.size(),
                             entropy(g.code_hist, g.code_total), h,
                             static_cast<unsigned long long>(g.code_total));
                first = false;
            }
            std::fprintf(f, "\n  },\n  \"q4k_blocks\": %llu\n}\n",
                         static_cast<unsigned long long>(total_q4k_blocks));
            std::fclose(f);
        }
    }
    (void)munmap(const_cast<std::uint8_t*>(base), size);
    close(fd);
    return 0;
}
