#pragma once

// Disk experts read from two drives: a directory holding byte-identical copies of the artifact's
// files (by file name) on a second drive, the mirror. Each read goes to one of the two copies by
// the stripe of its file offset, so the misses of a call spread over both drives, and a range is
// always read from the same copy, so the OS page cache never holds it twice.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#    include <sys/stat.h>
#endif

namespace ninfer {

// Asymmetric dual-NVMe weighted striping cycle (4 MiB period = 2.5 MiB primary + 1.5 MiB mirror).
// Both boundaries are 4 KiB-aligned for zero-copy O_DIRECT, giving 62.5% / 37.5% split on every
// ~4 MiB expert (matching SN850 ~6.3 GB/s + DRAM-less BG6 ~3.7 GB/s -> ~9.85 GB/s combined).
inline constexpr std::uint64_t kExpertMirrorStripe  = 4ULL << 20;
inline constexpr std::uint64_t kExpertMirrorPrimary = 2560ULL << 10;

// 0: the artifact's copy, 1: the mirror's.
[[nodiscard]] constexpr std::size_t expert_mirror_copy(std::uint64_t offset) noexcept {
    return (offset % kExpertMirrorStripe) < kExpertMirrorPrimary ? 0U : 1U;
}

// Bytes from `offset` until the next primary <-> mirror switch boundary.
[[nodiscard]] constexpr std::uint64_t expert_mirror_run_remaining(std::uint64_t offset) noexcept {
    const std::uint64_t pos = offset % kExpertMirrorStripe;
    return pos < kExpertMirrorPrimary ? (kExpertMirrorPrimary - pos)
                                      : (kExpertMirrorStripe - pos);
}

// The mirror copies of `files` in `directory`: each the same file name, a regular file of the same
// size whose first and last 64 KiB equal the original's. Throws std::invalid_argument naming the
// first copy that is missing or differs. An empty `directory` gives no copies.
[[nodiscard]] std::vector<std::filesystem::path>
expert_mirror_files(std::span<const std::filesystem::path> files,
                    const std::filesystem::path& directory);

// Returns true when every mirror copy is a full (non-sparse) byte-identical file rather than a
// sparse [2.5..4.0 MiB) stripe-band file, unlocking dynamic per-drive load balancing without
// static offset striping. Checks NINFER_FULL_MIRROR={0,1} override, POSIX allocated blocks
// (st_blocks * 512 >= 98% of st_size), and a 4 KiB content check inside the primary [0..2.5 MiB)
// band so zero-filled sparse copies never falsely trigger full-mirror mode.
[[nodiscard]] inline bool
expert_mirror_is_full(std::span<const std::filesystem::path> originals,
                      std::span<const std::filesystem::path> copies) noexcept {
    if (copies.empty() || copies.size() != originals.size()) { return false; }
    if (const char* env = std::getenv("NINFER_FULL_MIRROR"); env && env[0]) {
        if (env[0] == '0') { return false; }
        if (env[0] == '1') { return true; }
    }
    for (std::size_t i = 0; i < copies.size(); ++i) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(copies[i], ec);
        if (ec) { return false; }
#if defined(__linux__) || defined(__APPLE__)
        if (sz >= (8ULL << 20)) {
            struct stat st {};
            if (::stat(copies[i].c_str(), &st) != 0) { return false; }
            const std::uint64_t alloc_bytes = static_cast<std::uint64_t>(st.st_blocks) * 512ULL;
            if (alloc_bytes < (sz * 98ULL) / 100ULL) { return false; }
        }
#endif
        if (sz >= (4ULL << 20)) {
            constexpr std::uint64_t kProbeOff = 1ULL << 20; // inside primary [0..2.5 MiB) band
            std::array<char, 4096> a{}, b{};
            std::ifstream fa(originals[i], std::ios::binary);
            std::ifstream fb(copies[i], std::ios::binary);
            fa.seekg(static_cast<std::streamoff>(kProbeOff));
            fb.seekg(static_cast<std::streamoff>(kProbeOff));
            fa.read(a.data(), static_cast<std::streamsize>(a.size()));
            fb.read(b.data(), static_cast<std::streamsize>(b.size()));
            if (!fa || !fb || a != b) { return false; }
        }
    }
    return true;
}

} // namespace ninfer
