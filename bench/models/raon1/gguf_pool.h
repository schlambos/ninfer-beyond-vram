// Minimal GGUF reader: finds named tensors and reads their raw bytes (the real Raon-1 weights, so the
// microbench streams real data: random weights draw more power and clock lower on this card).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct GgufTensor { std::vector<std::uint64_t> dims; std::uint32_t type; std::uint64_t offset; };
struct GgufFile {
    FILE* f = nullptr; std::uint64_t data_start = 0; std::map<std::string, GgufTensor> t;
    template <class V> V rd() { V v; if (fread(&v, sizeof v, 1, f) != 1) throw 1; return v; }
    std::string rstr() { auto n = rd<std::uint64_t>(); std::string s(n, 0); if (n && fread(s.data(), 1, n, f) != n) throw 1; return s; }
    void skip_val(std::uint32_t ty) {
        switch (ty) {
        case 0: case 1: case 7: rd<std::uint8_t>(); break;
        case 2: case 3: rd<std::uint16_t>(); break;
        case 4: case 5: case 6: rd<std::uint32_t>(); break;
        case 8: rstr(); break;
        case 9: { auto et = rd<std::uint32_t>(); auto n = rd<std::uint64_t>(); for (std::uint64_t i = 0; i < n; ++i) skip_val(et); break; }
        case 10: case 11: case 12: rd<std::uint64_t>(); break;
        default: throw 2;
        }
    }
    bool open(const char* path) {
        f = fopen(path, "rb"); if (!f) return false;
        char magic[4]; if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4)) return false;
        rd<std::uint32_t>(); auto nt = rd<std::uint64_t>(); auto nkv = rd<std::uint64_t>();
        std::uint64_t align = 32;
        for (std::uint64_t i = 0; i < nkv; ++i) {
            auto k = rstr(); auto ty = rd<std::uint32_t>();
            if (k == "general.alignment" && ty == 4) align = rd<std::uint32_t>(); else skip_val(ty);
        }
        for (std::uint64_t i = 0; i < nt; ++i) {
            auto n = rstr(); auto nd = rd<std::uint32_t>(); GgufTensor g; for (std::uint32_t d = 0; d < nd; ++d) g.dims.push_back(rd<std::uint64_t>());
            g.type = rd<std::uint32_t>(); g.offset = rd<std::uint64_t>(); t[n] = g;
        }
        std::uint64_t pos = ftell(f); data_start = (pos + align - 1) / align * align;
        return true;
    }
    std::size_t bytes_of(const GgufTensor& g) {   // Q6_K 210/256, Q8_0 34/32
        std::uint64_t n = 1; for (auto d : g.dims) n *= d;
        return g.type == 14 ? n / 256 * 210 : g.type == 8 ? n / 32 * 34 : g.type == 30 ? n * 2 : g.type == 0 ? n * 4 : 0;
    }
    bool read(const std::string& name, std::vector<std::uint8_t>& out, std::uint64_t k, std::uint64_t rows) {
        auto it = t.find(name); if (it == t.end()) return false;
        if (it->second.dims.size() < 2 || it->second.dims[0] != k || it->second.dims[1] != rows) return false;
        out.resize(bytes_of(it->second));
        fseek(f, long(data_start + it->second.offset), SEEK_SET);
        return fread(out.data(), 1, out.size(), f) == out.size();
    }
};
