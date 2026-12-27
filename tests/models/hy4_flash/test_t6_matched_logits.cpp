// T6: matched-history logits. Runs one forced token history through the Hy4-Flash executor in one
// mode and writes every position's full-vocabulary logits as an NLG1 dump; tools/hy4_t6/
// logit_compare.py compares two dumps (same history, same width, same placement) bit for bit.
//
// NINFER_T6_MODE      decode  one token per forward (width 1)            [default]
//                     verify  windows of NINFER_T6_WIDTH tokens (width w)
// NINFER_T6_WIDTH     the verify window (default 4)
// NINFER_T6_STEPS     positions to capture after the prompt (default 8)
// NINFER_T6_TOKENS    text file of token ids separated by space/comma/newline: first
//                     NINFER_T6_PROMPT_LEN ids are the prompt, the rest the forced continuation
// NINFER_T6_PROMPT_LEN prompt length when NINFER_T6_TOKENS is given (default 9; minimum 2)
// NINFER_T6_OUT       the dump to write (default t6-<mode>.nlg)
// NINFER_T6_GRAPHS    0 disables CUDA graphs for the decode/verify path; unset/other enables them
//                     (first decode/verify of a width captures its graph and launches it at once)
// Rows in the dump are float32 converted bit-exactly from executor.logits' BF16 storage
// (uint16 bits << 16), reading column `column` at byte offset column * vocab * 2.
// Decode vs verify comparisons run:
//   logit_compare.py full decode.nlg verify.nlg --allow-width-diff
// NINFER_HY4_FLASH_ARTIFACT, NINFER_HY4_ENGRAM as the other Hy4 real tests use them.
//
// The history hash of a row is the FNV-1a 32 of every token fed before it, so two dumps match a
// row only when the model saw the same tokens. Real-model test: exits 77 without an artifact.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
std::uint32_t fnv(std::uint32_t h, std::int32_t token) {
    for (int i = 0; i < 4; ++i) {
        h = (h ^ std::uint32_t((token >> (8 * i)) & 0xFF)) * 16777619u;
    }
    return h;
}

struct Dump {
    std::FILE* f = nullptr;
    std::uint32_t rows = 0, vocab = 0;
    void open(const std::string& path, std::uint32_t v) {
        vocab = v;
        f = std::fopen(path.c_str(), "wb");
        if (!f) { throw std::runtime_error("cannot write " + path); }
        const char magic[4] = {'N', 'L', 'G', '1'};
        std::fwrite(magic, 1, 4, f);
        const std::uint32_t head[4] = {0, v, 0, 0};
        std::fwrite(head, sizeof head, 1, f); // rows patched at close
    }
    void row(std::uint32_t request, std::uint32_t position, std::uint32_t width,
             std::uint32_t column, std::int32_t fed, std::int32_t next, std::uint32_t history,
             const std::vector<float>& logits) {
        const std::uint32_t meta[4] = {request, position, width, column};
        const std::int32_t toks[2]  = {fed, next};
        std::fwrite(meta, sizeof meta, 1, f);
        std::fwrite(toks, sizeof toks, 1, f);
        std::fwrite(&history, sizeof history, 1, f);
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        ++rows;
    }
    void close() {
        std::fseek(f, 4, SEEK_SET);
        std::fwrite(&rows, sizeof rows, 1, f);
        std::fclose(f);
        f = nullptr;
    }
};

std::vector<std::int32_t> read_tokens(const char* path, std::size_t prompt_hint) {
    std::vector<std::int32_t> ids;
    if (path && *path) {
        std::ifstream in(path);
        if (!in) { throw std::runtime_error(std::string("cannot open NINFER_T6_TOKENS file: ") + path); }
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::size_t at = 0;
        while (at < text.size()) {
            while (at < text.size() && (text[at] == ' ' || text[at] == ',' || text[at] == '\n')) { ++at; }
            if (at >= text.size()) { break; }
            ids.push_back(std::int32_t(std::strtol(text.c_str() + at, nullptr, 10)));
            while (at < text.size() && text[at] != ' ' && text[at] != ',' && text[at] != '\n') { ++at; }
        }
        return ids;
    }
    // A fixed prompt and continuation: enough rows to compare, no tokenizer needed.
    const std::int32_t prompt[] = {1, 7, 3, 5, 2, 8, 6, 4, 9};
    ids.assign(std::begin(prompt), std::end(prompt));
    for (std::int32_t i = 0; i < 64; ++i) { ids.push_back(1000 + i * 7); }
    (void)prompt_hint;
    return ids;
}
} // namespace

int main() {
    using namespace ninfer;
    namespace hy4 = models::hy4_flash;
    const char* artifact = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Hy4-Flash matched logits: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    const std::string mode = std::getenv("NINFER_T6_MODE") ? std::getenv("NINFER_T6_MODE") : "decode";
    const std::uint32_t width = std::getenv("NINFER_T6_WIDTH") ? std::uint32_t(std::atoi(std::getenv("NINFER_T6_WIDTH"))) : 4;
    const std::uint32_t steps = std::getenv("NINFER_T6_STEPS") ? std::uint32_t(std::atoi(std::getenv("NINFER_T6_STEPS"))) : 8;
    const std::string out = std::getenv("NINFER_T6_OUT") ? std::getenv("NINFER_T6_OUT") : ("t6-" + mode + ".nlg");
    const char* graphs = std::getenv("NINFER_T6_GRAPHS");

    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact);
    const char* table_path = std::getenv("NINFER_HY4_ENGRAM");
    hy4::LoadOptions load{.artifact = artifact, .experts = ExpertResidency::Disk,
                          .engram_table = table_path ? table_path : ""};
    auto model = hy4::load_model(reader, load, device);
    hy4::ExecutorOptions options;
    options.prefill_chunk = 2048;
    options.max_context = std::max(2048U, steps + (std::getenv("NINFER_T6_PROMPT_LEN")
        ? std::uint32_t(std::strtoul(std::getenv("NINFER_T6_PROMPT_LEN"), nullptr, 10)) : 9U));
    options.cuda_graphs = !(graphs && std::strcmp(graphs, "0") == 0);
    options.expert_dma_share = 1.0F;
    if (model->config().engram.enabled()) {
        const auto table = hy4::engram_table_source(reader, artifact, model->config(),
                                                    load.engram_table, false);
        options.engram_table = table.layout;
        options.engram_format = table.row_format;
    }
    hy4::Executor executor(*model, device, options);
    executor.warm_up();

    const char* tok_path = std::getenv("NINFER_T6_TOKENS");
    const char* pl_env = std::getenv("NINFER_T6_PROMPT_LEN");
    const std::size_t prompt_n = (tok_path && *tok_path)
                                     ? (pl_env && *pl_env ? std::size_t(std::strtoul(pl_env, nullptr, 10)) : std::size_t(9))
                                     : std::size_t(9);
    if (prompt_n < 2) {
        std::cerr << "NINFER_T6_PROMPT_LEN must be >= 2\n";
        return 1;
    }
    std::vector<std::int32_t> ids = read_tokens(tok_path, prompt_n);
    if (ids.size() < prompt_n + steps) {
        std::cerr << "the token file holds " << ids.size() << " ids, the run needs "
                  << prompt_n + steps << '\n';
        return 1;
    }
    const std::uint32_t vocab = model->config().vocab_size;
    Dump dump;
    dump.open(out, vocab);
    std::vector<float> logits(vocab);

    const auto take = [&](std::uint32_t position, std::uint32_t w, std::uint32_t column,
                          std::int32_t fed, std::int32_t next, std::uint32_t history,
                          std::uint32_t rows) {
        // executor.logits() is BF16 shaped {vocab_size, rows} with row stride ne[0] elements:
        // copy exactly vocab BF16 words of column `column` and widen bit-exactly to float32.
        const auto tensor = executor.logits(rows);
        if (tensor.ne[0] != std::int64_t(vocab) || tensor.ne[1] <= std::int64_t(column) ||
            tensor.data == nullptr) {
            throw std::runtime_error("executor.logits shape does not match requested row/column");
        }
        std::vector<std::uint16_t> bf16_row(vocab);
        const auto* src_bytes = static_cast<const char*>(tensor.data) +
                                std::size_t(column) * std::size_t(tensor.ne[0]) * sizeof(std::uint16_t);
        // Do not block delivery on the driver lock for a pageable D2H.
        CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
        CUDA_CHECK(cudaMemcpyAsync(bf16_row.data(), src_bytes, std::size_t(vocab) * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, executor.head_stream()));
        CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
        executor.check_experts();
        for (std::size_t i = 0; i < vocab; ++i) {
            const std::uint32_t bits = std::uint32_t(bf16_row[i]) << 16;
            std::memcpy(&logits[i], &bits, sizeof(float));
        }
        dump.row(1, position, w, column, fed, next, history, logits);
    };

    executor.reset(0);
    const std::span<const std::int32_t> prompt(ids.data(), prompt_n);
    executor.forward(0, prompt, 1);
    std::uint32_t history = 2166136261u;
    for (std::int32_t t : prompt) { history = fnv(history, t); }

    if (mode == "decode") {
        for (std::uint32_t i = 0; i < steps; ++i) {
            const std::int32_t tok = ids[prompt_n + i];
            const std::uint32_t before = history;
            history = fnv(history, tok);
            const std::uint32_t seq = 0;
            executor.decode({&seq, 1}, {&tok, 1});
            take(std::uint32_t(prompt_n + i), 1, 0, tok,
                 i + 1 < steps ? ids[prompt_n + i + 1] : -1, history, 1);
            (void)before;
        }
    } else if (mode == "verify") {
        std::uint32_t done = 0;
        while (done < steps) {
            const std::uint32_t w = std::min(width, steps - done);
            std::vector<std::int32_t> tokens(ids.begin() + prompt_n + done,
                                             ids.begin() + prompt_n + done + w);
            std::vector<std::uint32_t> histories(w);
            std::uint32_t h = history;
            for (std::uint32_t j = 0; j < w; ++j) {
                h = fnv(h, tokens[j]);
                histories[j] = h;
            }
            const std::uint32_t seq = 0;
            executor.verify({&seq, 1}, tokens, {&w, 1});
            for (std::uint32_t j = 0; j < w; ++j) {
                take(std::uint32_t(prompt_n + done + j), w, j, tokens[j],
                     done + j + 1 < steps ? ids[prompt_n + done + j + 1] : -1, histories[j], w);
            }
            executor.commit({&seq, 1}, {&w, 1});
            executor.spec_commit({&w, 1});
            history = histories[w - 1];
            done += w;
        }
    } else {
        std::cerr << "unknown NINFER_T6_MODE " << mode << '\n';
        return 1;
    }
    dump.close();
    std::cout << "wrote " << out << ": " << dump.rows << " rows of " << vocab << " logits\n";
    return 0;
}
