#pragma once

#include <cstdint>

namespace ninfer::models::muse_glimmer::codec {

// Gemini's universal MSB-pair code. Canonical order, MSB first within a
// codeword. A group of 16 blocks gives a warp 32 independent bit cursors.
struct Codebook {
    std::uint8_t length[16]{8, 5, 5, 8, 5, 2, 3, 5, 6, 3, 2, 5, 8, 5, 5, 8};
    std::uint8_t code[16]{};
    std::uint8_t decode[256]{};

    constexpr Codebook() {
        int start = 0;
        for (int n = 1; n <= 8; ++n) {
            for (int i = 0; i < 16; ++i) {
                if (length[i] != n) { continue; }
                code[i] = std::uint8_t(start >> (8 - n));
                // Deposit the two pairs directly into the vacant nibble bits.
                for (int k = 0; k < (1 << (8 - n)); ++k) {
                    decode[start++] =
                        std::uint8_t((i & 3) * 4 + (i >> 2) * 64 + (n & 3) + (n >> 2) * 16);
                }
            }
        }
    }
};

inline constexpr Codebook book{};
} // namespace ninfer::models::muse_glimmer::codec
