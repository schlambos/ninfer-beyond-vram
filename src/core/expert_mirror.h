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

// Bytes of one stripe: a read starting in an even stripe goes to the artifact's copy, in an odd
// one to the mirror's.
inline constexpr std::uint64_t kExpertMirrorStripe = 1ULL << 20;

// 0: the artifact's copy, 1: the mirror's.
[[nodiscard]] constexpr std::size_t expert_mirror_copy(std::uint64_t offset) noexcept {
    return static_cast<std::size_t>((offset / kExpertMirrorStripe) & 1U);
}

// Bytes from `offset` until the next stripe boundary. The rectified transport planner uses this
// for its non-full-mirror fallback; the STQ line retains its original 1 MiB stripe above.
[[nodiscard]] constexpr std::uint64_t expert_mirror_run_remaining(std::uint64_t offset) noexcept {
    return kExpertMirrorStripe - (offset % kExpertMirrorStripe);
}

// Full-mirror detection adapted from the rectified Q4 champion's expert_mirror.h. It is deliberately
// separate from the stripe policy: only a complete, non-sparse, byte-identical copy unlocks LPT.
// NINFER_FULL_MIRROR={0,1} remains an explicit override for validation and recovery.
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
            constexpr std::uint64_t kProbeOff = 1ULL << 20;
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

// The mirror copies of `files` in `directory`: each the same file name, a regular file of the same
// size whose first and last 64 KiB equal the original's. Throws std::invalid_argument naming the
// first copy that is missing or differs. An empty `directory` gives no copies.
[[nodiscard]] std::vector<std::filesystem::path>
expert_mirror_files(std::span<const std::filesystem::path> files,
                    const std::filesystem::path& directory);

// The files that experts are read from: `files`, then their mirror copies.
[[nodiscard]] std::vector<std::filesystem::path>
expert_read_files(std::span<const std::filesystem::path> files,
                  const std::filesystem::path& directory);

} // namespace ninfer
