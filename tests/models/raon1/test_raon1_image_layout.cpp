// The byte layout of a Raon-1 Mini sequence image (models/raon1/image_layout.h): the block-major layout
// that --host-cache-sharing gives the context cache's images, against the layout every earlier image
// had. Host only: the "device" is plain memory with the model's real shapes (18 RDA layers, 7 MLA
// layers of 576 BF16 per position), and the copies are memcpy. Checks, for both layouts:
//  * the runs tile the image exactly (nothing copied twice or left out);
//  * the legacy layout is byte for byte the layout the executor wrote before (RDA state, RDA conv,
//    then each MLA layer's rows, layer after layer);
//  * save then load restores the device state bit for bit, whichever layout wrote it;
//  * in the block layout, images of one sequence state at two positions with the same whole blocks
//    start with identical bytes (so the store can share their pages), and in the legacy layout they
//    do not.

#include "core/image_blocks.h"
#include "models/raon1/image_layout.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::raon1;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr std::uint64_t kPage = std::uint64_t(8) << 20; // ContextImageStore::kPageBytes

// The model's real image shape (Raon-1 Mini: 18 RDA layers, 7 MLA layers, kv_lora 512 + rope 64).
ImageShape real_shape() {
    return ImageShape{.mla_layers      = 7,
                      .mla_row_bytes   = 576 * 2,
                      .rda_state_bytes = 18ULL * 40 * 128 * 128 * sizeof(float),
                      .rda_conv_bytes  = 18ULL * 9 * 5120 * sizeof(float)};
}

// A sequence's device state: every MLA layer's rows (capacity `rows`) and the RDA state and conv.
struct Device {
    std::vector<std::vector<std::uint8_t>> mla;
    std::vector<std::uint8_t> state, conv;
    std::uint64_t row_bytes = 0;
};

std::uint8_t pattern(std::uint64_t seed, std::uint64_t at) {
    std::uint64_t x = (at + 1) * 0x9E3779B97F4A7C15ULL ^ (seed * 0xD6E8FEB86659FD93ULL);
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 32;
    return std::uint8_t(x);
}

Device make_device(const ImageShape& shape, std::uint32_t rows, std::uint64_t seed) {
    Device d;
    d.row_bytes = shape.mla_row_bytes;
    for (std::uint32_t l = 0; l < shape.mla_layers; ++l) {
        auto& layer = d.mla.emplace_back(std::uint64_t(rows) * shape.mla_row_bytes);
        for (std::uint64_t i = 0; i < layer.size(); ++i) { layer[i] = pattern(seed + l, i); }
    }
    d.state.resize(shape.rda_state_bytes);
    d.conv.resize(shape.rda_conv_bytes);
    for (std::uint64_t i = 0; i < d.state.size(); ++i) { d.state[i] = pattern(seed + 100, i); }
    for (std::uint64_t i = 0; i < d.conv.size(); ++i) { d.conv[i] = pattern(seed + 200, i); }
    return d;
}

Device blank_device(const ImageShape& shape, std::uint32_t rows) {
    Device d;
    d.row_bytes = shape.mla_row_bytes;
    d.mla.assign(shape.mla_layers, std::vector<std::uint8_t>(std::uint64_t(rows) * shape.mla_row_bytes));
    d.state.resize(shape.rda_state_bytes);
    d.conv.resize(shape.rda_conv_bytes);
    return d;
}

std::uint64_t image_size(const ImageShape& shape, std::uint32_t position) {
    return shape.state_bytes() + shape.context_bytes(position);
}

// The device bytes a run names.
std::uint8_t* source(Device& d, const ImageRun& run) {
    switch (run.part) {
    case ImagePart::MlaRows: return d.mla.at(run.layer).data() + run.offset;
    case ImagePart::RdaState: return d.state.data() + run.offset;
    case ImagePart::RdaConv: return d.conv.data() + run.offset;
    }
    return nullptr;
}

// What the executor did before this change (Executor::save_image of 1add45b89), transcribed: the RDA
// state, the RDA conv, then every MLA layer's rows [0, position) one layer after the other.
std::vector<std::uint8_t> legacy_save(const ImageShape& shape, Device& d, std::uint32_t position) {
    std::vector<std::uint8_t> out;
    out.insert(out.end(), d.state.begin(), d.state.end());
    out.insert(out.end(), d.conv.begin(), d.conv.end());
    const std::uint64_t mla_bytes = std::uint64_t(position) * shape.mla_row_bytes;
    for (auto& layer : d.mla) { out.insert(out.end(), layer.begin(), layer.begin() + mla_bytes); }
    return out;
}

std::vector<std::uint8_t> save(const ImageShape& shape, Device& d, std::uint32_t position,
                               bool blocks) {
    std::vector<std::uint8_t> out(image_size(shape, position));
    std::uint64_t at = 0;
    walk_image(shape, position, blocks, [&](const ImageRun& run) {
        CHECK(at + run.bytes <= out.size());
        std::memcpy(out.data() + at, source(d, run), run.bytes);
        at += run.bytes;
    });
    CHECK(at == out.size());
    return out;
}

void load(const ImageShape& shape, Device& d, const std::vector<std::uint8_t>& image,
          std::uint32_t position, bool blocks) {
    std::uint64_t at = 0;
    walk_image(shape, position, blocks, [&](const ImageRun& run) {
        CHECK(at + run.bytes <= image.size());
        std::memcpy(source(d, run), image.data() + at, run.bytes);
        at += run.bytes;
    });
    CHECK(at == image.size());
}

// The runs tile the image: the parts' device ranges are covered exactly once.
void check_tiling(const ImageShape& shape, std::uint32_t position, bool blocks) {
    std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> rows(shape.mla_layers);
    int states = 0, convs = 0;
    std::uint64_t total = 0;
    walk_image(shape, position, blocks, [&](const ImageRun& run) {
        CHECK(run.bytes > 0);
        total += run.bytes;
        switch (run.part) {
        case ImagePart::MlaRows:
            CHECK(run.layer < shape.mla_layers);
            CHECK(run.offset % shape.mla_row_bytes == 0 && run.bytes % shape.mla_row_bytes == 0);
            rows[run.layer].emplace_back(run.offset, run.offset + run.bytes);
            break;
        case ImagePart::RdaState:
            CHECK(run.offset == 0 && run.bytes == shape.rda_state_bytes);
            ++states;
            break;
        case ImagePart::RdaConv:
            CHECK(run.offset == 0 && run.bytes == shape.rda_conv_bytes);
            ++convs;
            break;
        }
    });
    CHECK(total == image_size(shape, position));
    CHECK(states == 1 && convs == 1);
    for (auto& layer : rows) {
        std::sort(layer.begin(), layer.end());
        std::uint64_t next = 0;
        for (const auto& [begin, end] : layer) {
            CHECK(begin == next);
            next = end;
        }
        CHECK(next == std::uint64_t(position) * shape.mla_row_bytes);
    }
}

void check_layouts_tile() {
    const ImageShape shape = real_shape();
    for (const std::uint32_t position :
         {0U, 1U, 511U, 1023U, 1024U, 1025U, 2048U, 2049U, 4096U, 42240U, 42963U, 129480U}) {
        check_tiling(shape, position, false);
        check_tiling(shape, position, true);
    }
}

// whole_image_blocks, and the stable bytes it gives the store (whole pages of them are shared).
void check_stable_region() {
    const ImageShape shape = real_shape();
    CHECK(whole_image_blocks(0) == 0 && whole_image_blocks(1) == 0 && whole_image_blocks(1024) == 0);
    CHECK(whole_image_blocks(1025) == 1 && whole_image_blocks(2048) == 1 && whole_image_blocks(2049) == 2);
    // Without --host-cache-sharing nothing is stable.
    CHECK(stable_image_bytes(shape, 42963, false) == 0);
    // The prompt of the 43K warm follow-up fixture: 41 whole blocks, 40 whole pages of 8 MiB.
    const std::uint64_t stable = stable_image_bytes(shape, 42963, true);
    CHECK(stable == 41ULL * 1024 * 7 * 1152);
    CHECK(stable / kPage == 40);
    // The checkpoint and the departure image of the same document (42,240 and 42,752 tokens) hold
    // the same whole blocks as its anchor (42,955) and endpoint (42,970): one block set, 40 pages.
    for (const std::uint32_t position : {42240U, 42752U, 42955U, 42970U}) {
        CHECK(stable_image_bytes(shape, position, true) == stable);
    }
    // The leading runs of the block layout are exactly the stable bytes.
    std::uint64_t leading = 0;
    bool in_blocks        = true;
    walk_image(shape, 42963, true, [&](const ImageRun& run) {
        const bool whole = run.part == ImagePart::MlaRows &&
                           run.bytes == std::uint64_t(kImageBlockTokens) * shape.mla_row_bytes &&
                           run.offset + run.bytes <= 41ULL * kImageBlockTokens * shape.mla_row_bytes;
        if (in_blocks && whole) {
            leading += run.bytes;
        } else {
            in_blocks = false;
        }
    });
    CHECK(leading == stable);
    // The image itself is no larger: sharing changes the order, not the size.
    CHECK(image_size(shape, 42963) == shape.state_bytes() + 42963ULL * 7 * 1152);
}

// The legacy layout is the old layout, byte for byte; both layouts save and load a state exactly.
void check_round_trip(std::uint32_t position) {
    const ImageShape shape = real_shape();
    const std::uint32_t capacity = position + 700; // rows past `position` are never saved
    Device source_state = make_device(shape, capacity, 7);

    const auto old_image = legacy_save(shape, source_state, position);
    const auto legacy    = save(shape, source_state, position, false);
    CHECK(legacy.size() == old_image.size());
    CHECK(std::memcmp(legacy.data(), old_image.data(), old_image.size()) == 0);

    for (const bool blocks : {false, true}) {
        const auto image = blocks ? save(shape, source_state, position, true) : legacy;
        Device loaded    = blank_device(shape, capacity);
        load(shape, loaded, image, position, blocks);
        CHECK(loaded.state == source_state.state);
        CHECK(loaded.conv == source_state.conv);
        for (std::uint32_t l = 0; l < shape.mla_layers; ++l) {
            const std::uint64_t used = std::uint64_t(position) * shape.mla_row_bytes;
            CHECK(std::memcmp(loaded.mla[l].data(), source_state.mla[l].data(), used) == 0);
            // Rows past the position were not part of the image.
            for (std::uint64_t i = used; i < used + 64; ++i) { CHECK(loaded.mla[l][i] == 0); }
        }
    }
    // An old image loads into the same state through the legacy walk: both layouts hold one state.
    Device from_legacy = blank_device(shape, capacity);
    load(shape, from_legacy, old_image, position, false);
    Device from_blocks = blank_device(shape, capacity);
    load(shape, from_blocks, save(shape, source_state, position, true), position, true);
    CHECK(from_legacy.mla == from_blocks.mla && from_legacy.state == from_blocks.state &&
          from_legacy.conv == from_blocks.conv);
}

// One sequence's images at two positions of one state, as the context cache keeps them: the second
// image is the first image's state plus later rows (a prompt that went on) and a later recurrent state.
void check_sharing(std::uint32_t first_position, std::uint32_t second_position) {
    const ImageShape shape = real_shape();
    CHECK(first_position < second_position);
    const std::uint32_t capacity = second_position + 16;
    Device a = make_device(shape, capacity, 11);
    // The same sequence later: its MLA rows below first_position are unchanged (append-only), the rows
    // from there differ, and the recurrent state has moved on.
    Device b = a;
    for (std::uint32_t l = 0; l < shape.mla_layers; ++l) {
        for (std::uint64_t i = std::uint64_t(first_position) * shape.mla_row_bytes;
             i < b.mla[l].size(); ++i) {
            b.mla[l][i] = pattern(500 + l, i);
        }
    }
    for (std::uint64_t i = 0; i < b.state.size(); ++i) { b.state[i] = pattern(600, i); }
    for (std::uint64_t i = 0; i < b.conv.size(); ++i) { b.conv[i] = pattern(700, i); }

    const auto first_blocks  = save(shape, a, first_position, true);
    const auto second_blocks = save(shape, b, second_position, true);
    // The whole blocks the shorter image has are the leading bytes of both.
    const std::uint64_t common = std::min(stable_image_bytes(shape, first_position, true),
                                          stable_image_bytes(shape, second_position, true));
    CHECK(common == stable_image_bytes(shape, first_position, true));
    CHECK(common > 0);
    CHECK(std::memcmp(first_blocks.data(), second_blocks.data(), common) == 0);
    // Whole pages of the stable bytes are the pages the store shares, equal page for page.
    const std::uint64_t shared_pages = common / kPage;
    CHECK(shared_pages > 0);
    CHECK(std::memcmp(first_blocks.data(), second_blocks.data(), shared_pages * kPage) == 0);
    // Past them the images differ (the rows past the first image and the recurrent state).
    CHECK(std::memcmp(first_blocks.data() + common, second_blocks.data() + common,
                      std::min(first_blocks.size(), second_blocks.size()) - common) != 0);

    // The legacy layout starts with the recurrent state, which differs: nothing to share.
    const auto first_legacy  = save(shape, a, first_position, false);
    const auto second_legacy = save(shape, b, second_position, false);
    CHECK(std::memcmp(first_legacy.data(), second_legacy.data(), kPage) != 0);
}

// The leading runs of two images of one state agree run for run (same part, layer, offset, bytes)
// through the whole blocks they both start with: checked at the real shape and real positions of the
// 43K fixture without materializing 400 MB images.
void check_leading_runs_agree() {
    const ImageShape shape = real_shape();
    std::vector<ImageRun> a, b;
    walk_image(shape, 42240, true, [&](const ImageRun& r) { a.push_back(r); });
    walk_image(shape, 42970, true, [&](const ImageRun& r) { b.push_back(r); });
    const std::uint32_t blocks = whole_image_blocks(42240);
    CHECK(blocks == 41 && blocks == whole_image_blocks(42970));
    const std::size_t leading = std::size_t(blocks) * shape.mla_layers;
    CHECK(a.size() > leading && b.size() > leading);
    for (std::size_t i = 0; i < leading; ++i) {
        CHECK(a[i].part == b[i].part && a[i].layer == b[i].layer && a[i].offset == b[i].offset &&
              a[i].bytes == b[i].bytes);
    }
    // Block-major: the first run is block 0 of layer 0, the next layer 1's block 0, ...
    CHECK(a[0].layer == 0 && a[0].offset == 0);
    CHECK(a[1].layer == 1 && a[1].offset == 0);
    CHECK(a[shape.mla_layers].layer == 0 &&
          a[shape.mla_layers].offset == std::uint64_t(kImageBlockTokens) * shape.mla_row_bytes);
}

// ImageFloors: the lowest position a sequence went back to since its last take or load.
void check_floors() {
    ImageFloors floors;
    floors.assign(2);
    CHECK(floors.take(0) == 0); // 0 at first: nothing shared yet
    CHECK(floors.take(0) == ~0U);
    floors.lower(0, 5000);
    floors.lower(0, 9000);
    CHECK(floors.take(0) == 5000);
    floors.lower(0, 0);
    floors.loaded(0); // a loaded image's state holds all its pages
    CHECK(floors.take(0) == ~0U);
    floors.lower(1, 42240);
    CHECK(floors.take(1) == 0); // sequence 1 never took: still at its first value
}

} // namespace

int main() {
    check_layouts_tile();
    check_stable_region();
    check_leading_runs_agree();
    check_floors();
    // Positions around the block boundary and with a partial last block; the images are 100 to
    // 130 MB each, with the model's real 47 MB of RDA state.
    for (const std::uint32_t position : {1U, 1023U, 1024U, 1025U, 2500U, 5000U}) {
        check_round_trip(position);
    }
    check_sharing(2500, 5000);  // two blocks shared of the second image's four
    check_sharing(4000, 4090);  // the same three whole blocks, different tails
    check_sharing(3000, 3070);  // the same two whole blocks
    std::printf("ALL RAON-1 IMAGE LAYOUT TESTS PASSED\n");
    return 0;
}
