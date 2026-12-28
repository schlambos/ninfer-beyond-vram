#pragma once

// The byte layout of a Raon-1 Mini sequence image (the host-page image the context cache keeps of a
// sequence's state: runtime/engine/context_image_store.h), and a walk over it that the executor
// copies by and the unit test checks.
//
// Two layouts, one image size (Executor::image_bytes):
//
//   legacy (--no-host-cache-sharing):  RDA state | RDA conv | MLA layer 0 rows [0,P) | ... layer L-1 | drafter
//   blocks (--host-cache-sharing):     for each whole block b of kImageBlockTokens positions, for each MLA
//                                      layer, rows [b*1024, (b+1)*1024) | the tail rows [whole*1024, P) of
//                                      each layer | RDA state | RDA conv | drafter
//
// In the block layout the image starts with the append-only MLA rows of its whole blocks, block after
// block, so every later image of the same sequence state repeats those bytes at the same offsets, and
// the store keeps them once as shared host pages (Executor::image_stable_bytes). The recurrent state, the
// drafter's rings and the partial last block change with every position and stay private to an image.
//
// Ported/adapted from iamwavecut/ninfer-all@4dd9a2934 src/models/inkling2/executor.cpp copy_image and
// src/core/image_blocks.h (Apache-2.0; the same walk, in tree for five sibling models), and from the
// previous run's shared-kv-proposed.diff (raon-opt-20261227T135423Z). The copy plan is separated from
// the CUDA copies so that tests/models/raon1/test_raon1_image_layout.cpp can compare it with the old
// layout and check the sharing property without a device.

#include "core/image_blocks.h"

#include <cstdint>

namespace ninfer::models::raon1 {

// What the image is made of.
struct ImageShape {
    std::uint32_t mla_layers      = 0;
    std::uint64_t mla_row_bytes   = 0; // one position of one MLA layer (kv_lora + rope, BF16)
    std::uint64_t rda_state_bytes = 0; // every RDA layer's recurrent state
    std::uint64_t rda_conv_bytes  = 0; // every RDA layer's convolution state

    [[nodiscard]] constexpr std::uint64_t context_bytes(std::uint32_t positions) const noexcept {
        return std::uint64_t(positions) * mla_layers * mla_row_bytes;
    }
    // Everything but the context rows and the drafter.
    [[nodiscard]] constexpr std::uint64_t state_bytes() const noexcept {
        return rda_state_bytes + rda_conv_bytes;
    }
};

enum class ImagePart : std::uint8_t { MlaRows, RdaState, RdaConv };

// One run of an image, in image order: `bytes` of `part`, from `offset` bytes into that part's device
// source (for MlaRows: into MLA layer `layer`'s rows of the sequence, from row 0).
struct ImageRun {
    ImagePart part       = ImagePart::MlaRows;
    std::uint32_t layer  = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

// The whole blocks an image at `position` starts with: none unless the image is block-major.
[[nodiscard]] constexpr std::uint32_t image_stable_blocks(std::uint32_t position,
                                                          bool blocks) noexcept {
    return blocks ? whole_image_blocks(position) : 0U;
}

// The stable bytes at the start of an image at `position` (the context rows of its whole blocks).
[[nodiscard]] constexpr std::uint64_t stable_image_bytes(const ImageShape& shape,
                                                         std::uint32_t position,
                                                         bool blocks) noexcept {
    return shape.context_bytes(image_stable_blocks(position, blocks) * kImageBlockTokens);
}

// Calls emit(ImageRun) for every run of an image at `position`, in image order, up to where the
// drafter's section begins (its size and copy belong to the drafter).
template <class Emit>
void walk_image(const ImageShape& shape, std::uint32_t position, bool blocks, Emit&& emit) {
    const auto mla = [&](std::uint32_t first, std::uint32_t count) {
        if (count == 0) { return; }
        for (std::uint32_t layer = 0; layer < shape.mla_layers; ++layer) {
            emit(ImageRun{ImagePart::MlaRows, layer, std::uint64_t(first) * shape.mla_row_bytes,
                          std::uint64_t(count) * shape.mla_row_bytes});
        }
    };
    if (blocks) {
        const std::uint32_t whole = image_stable_blocks(position, true) * kImageBlockTokens;
        for (std::uint32_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            mla(begin, kImageBlockTokens);
        }
        mla(whole, position - whole);
    }
    emit(ImageRun{ImagePart::RdaState, 0, 0, shape.rda_state_bytes});
    emit(ImageRun{ImagePart::RdaConv, 0, 0, shape.rda_conv_bytes});
    if (!blocks) { mla(0, position); }
}

} // namespace ninfer::models::raon1
