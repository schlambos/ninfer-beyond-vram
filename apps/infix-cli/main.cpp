// ninfer-infix: development runner for the InfiX-V1-preview family (src/models/infix_v1).
// It loads the artifact written by tools.convert --recipe infix_v1, runs prompt tokens and greedy or
// sampled generation through the family's executor, and reports timings, memory and expert cache
// statistics. Tokenization and chat templates are applied by the Python driver around this binary.

#include "core/device.h"
#include "models/infix_v1/executor.h"
#include "models/infix_v1/model.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

std::vector<std::int32_t> read_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::vector<std::int32_t> out;
    std::string token;
    while (in >> token) {
        for (char& ch : token) {
            if (ch == '[' || ch == ']' || ch == ',' || ch == '{' || ch == '}') { ch = ' '; }
        }
        std::istringstream part(token);
        std::int32_t value;
        while (part >> value) { out.push_back(value); }
    }
    return out;
}

std::vector<float> last_logits(const ninfer::models::infix_v1::Executor& executor) {
    const std::uint32_t vocab = executor.vocab();
    if (executor.logit_rows() == 0) { throw std::runtime_error("no logits produced"); }
    std::vector<__nv_bfloat16> host(static_cast<std::size_t>(vocab), __float2bfloat16(0.0f));
    const auto* src = executor.logits_data() +
                      std::size_t(executor.logit_rows() - 1) * std::size_t(vocab);
    if (cudaMemcpy(host.data(), src, std::size_t(vocab) * 2, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        throw std::runtime_error("logits copy failed");
    }
    std::vector<float> out(static_cast<std::size_t>(vocab), 0.0f);
    for (std::uint32_t i = 0; i < vocab; ++i) { out[i] = __bfloat162float(host[i]); }
    return out;
}

int sample_token(const std::vector<float>& logits, float temperature, int top_k, float top_p,
                 std::mt19937_64& rng) {
    const int vocab = int(logits.size());
    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > logits[best]) { best = i; }
        }
        return best;
    }
    std::vector<std::pair<float, int>> scored(static_cast<std::size_t>(vocab), {0.0f, 0});
    for (int i = 0; i < vocab; ++i) { scored[std::size_t(i)] = {logits[std::size_t(i)] / temperature, i}; }
    const int keep = top_k > 0 ? std::min(top_k, vocab) : vocab;
    std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                      [](const auto& a, const auto& b) {
                          return a.first > b.first ||
                                 (a.first == b.first && a.second < b.second);
                      });
    std::vector<double> probs(static_cast<std::size_t>(keep), 0.0);
    double total = 0.0;
    const double max_logit = double(scored[0].first);
    for (int i = 0; i < keep; ++i) {
        probs[std::size_t(i)] = std::exp(double(scored[std::size_t(i)].first) - max_logit);
        total += probs[std::size_t(i)];
    }
    if (top_p < 1.0f) {
        double cumulative = 0.0;
        int cut = keep;
        for (int i = 0; i < keep; ++i) {
            cumulative += probs[std::size_t(i)] / total;
            if (cumulative >= top_p) {
                cut = i + 1;
                break;
            }
        }
        probs.resize(std::size_t(cut));
        total = 0.0;
        for (double p : probs) { total += p; }
    }
    std::uniform_real_distribution<double> dist(0.0, total);
    const double draw = dist(rng);
    double running    = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        running += probs[i];
        if (draw <= running) { return scored[i].second; }
    }
    return scored[probs.size() - 1].second;
}

void usage() {
    std::cerr <<
        "usage: ninfer-infix --model ARTIFACT [options]\n"
        "  --prompt-ids-file FILE     whitespace/comma separated prompt token ids\n"
        "  --prompt-ids LIST          inline prompt token ids\n"
        "  --max-new N                tokens to generate (default 8; 0 = logits only)\n"
        "  --temperature T            sampling temperature, 0 = greedy (default 0)\n"
        "  --top-k N                  top-k sampling (default 0 = all)\n"
        "  --top-p P                  nucleus sampling (default 1.0)\n"
        "  --seed N                   sampler seed (default 1)\n"
        "  --stop-id N                stop after emitting this token id (default 1)\n"
        "  --max-context N            context capacity (default 4096)\n"
        "  --prefill-chunk N          prompt chunk (default 256)\n"
        "  --experts device|host|disk expert residency (default device)\n"
        "  --expert-cache-mib N       device expert cache budget (host/disk)\n"
        "  --expert-host-mib N        pinned host expert cap\n"
        "  --expert-locked-mib N      locked host cap\n"
        "  --expert-keep-free-mib N   device bytes left free beside the expert banks (default 256)\n"
        "  --host-embedding           keep the token embedding in host memory, not VRAM\n"
        "  --logits-file PATH         write float32 logits of the prompt's last token\n"
        "  --out-tokens-file PATH     write generated token ids\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path, prompt_file, prompt_inline, experts = "device";
    std::string logits_file, tokens_file;
    bool host_embedding = false;
    int max_new = 8;
    float temperature = 0.0f, top_p = 1.0f;
    int top_k          = 0;
    int stop_id        = 1;
    std::uint64_t seed = 1;
    std::uint32_t max_context   = 4096;
    std::uint32_t prefill_chunk = 256;
    std::optional<std::uint64_t> cache_mib, host_mib, locked_mib, keep_free_mib;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto next = [&]() -> std::string {
                if (++i >= argc) { throw std::runtime_error("missing value for " + arg); }
                return argv[i];
            };
            if (arg == "--help" || arg == "-h") { usage(); return 0; }
            else if (arg == "--model") { model_path = next(); }
            else if (arg == "--prompt-ids-file") { prompt_file = next(); }
            else if (arg == "--prompt-ids") { prompt_inline = next(); }
            else if (arg == "--max-new") { max_new = std::stoi(next()); }
            else if (arg == "--temperature") { temperature = std::stof(next()); }
            else if (arg == "--top-k") { top_k = std::stoi(next()); }
            else if (arg == "--top-p") { top_p = std::stof(next()); }
            else if (arg == "--seed") { seed = std::stoull(next()); }
            else if (arg == "--stop-id") { stop_id = std::stoi(next()); }
            else if (arg == "--max-context") { max_context = std::stoul(next()); }
            else if (arg == "--prefill-chunk") { prefill_chunk = std::stoul(next()); }
            else if (arg == "--experts") { experts = next(); }
            else if (arg == "--expert-cache-mib") { cache_mib = std::stoull(next()); }
            else if (arg == "--expert-host-mib") { host_mib = std::stoull(next()); }
            else if (arg == "--expert-locked-mib") { locked_mib = std::stoull(next()); }
            else if (arg == "--expert-keep-free-mib") { keep_free_mib = std::stoull(next()); }
            else if (arg == "--host-embedding") { host_embedding = true; }
            else if (arg == "--logits-file") { logits_file = next(); }
            else if (arg == "--out-tokens-file") { tokens_file = next(); }
            else { usage(); throw std::runtime_error("unknown option " + arg); }
        }
        if (model_path.empty()) { usage(); return 2; }
        std::vector<std::int32_t> prompt;
        if (!prompt_file.empty()) { prompt = read_ids(prompt_file); }
        else if (!prompt_inline.empty()) {
            std::string copy = prompt_inline;
            for (char& ch : copy) {
                if (ch == ',' || ch == '[' || ch == ']' || ch == '{' || ch == '}') { ch = ' '; }
            }
            std::istringstream in(copy);
            std::int32_t v;
            while (in >> v) { prompt.push_back(v); }
        }
        if (prompt.empty()) { std::cerr << "no prompt tokens\n"; return 2; }
        if (max_new < 0) { throw std::runtime_error("--max-new must be >= 0"); }

        const auto load_start = Clock::now();
        ninfer::DeviceContext device(0);
        ninfer::models::infix_v1::LoadOptions load;
        load.artifact = model_path;
        if (experts == "host") {
            load.experts = ninfer::ExpertResidency::Host;
        } else if (experts == "disk") {
            load.experts = ninfer::ExpertResidency::Disk;
        } else if (experts != "device") {
            throw std::runtime_error("--experts must be device, host or disk");
        }
        if (host_mib) { load.expert_host_bytes = *host_mib << 20; }
        load.host_embedding = host_embedding;
        if (locked_mib) { load.expert_locked_bytes = *locked_mib << 20; }
        auto model = ninfer::models::infix_v1::load_model(model_path, device, load);
        device.synchronize();
        const double load_seconds = seconds(load_start, Clock::now());

        ninfer::models::infix_v1::ExecutorOptions options;
        options.max_context    = max_context;
        options.prefill_chunk  = prefill_chunk;
        options.sequences      = 1;
        options.max_logit_rows = 2;
        if (cache_mib) { options.expert_cache_bytes = *cache_mib << 20; }
        if (keep_free_mib) { options.expert_keep_free_bytes = *keep_free_mib << 20; }
        ninfer::models::infix_v1::Executor executor(*model, device, options);
        const auto memory  = executor.memory();
        const auto& config = model->config();
        std::cout << "{\"event\":\"loaded\",\"artifact_id\":\"" << model->artifact_id_hex()
                  << "\",\"load_seconds\":" << load_seconds
                  << ",\"experts\":\"" << experts << "\""
                  << ",\"weight_formats\":\"bf16+gguf_mxfp4\""
                  << ",\"device_weights_bytes\":" << memory.weights_bytes
                  << ",\"kv_bytes\":" << memory.kv_bytes
                  << ",\"workspace_bytes\":" << memory.workspace_bytes
                  << ",\"expert_cache_bytes\":" << memory.experts.cache_bytes
                  << ",\"expert_bank_bytes\":" << memory.experts.bank_bytes
                  << ",\"expert_cache_slots\":" << memory.experts.cache_slots
                  << ",\"expert_banks\":" << memory.experts.banks
                  << ",\"expert_pinned_bytes\":" << model->expert_pinned_bytes()
                  << ",\"expert_file_bytes\":" << model->expert_file_bytes()
                  << ",\"hidden_size\":" << config.hidden_size
                  << ",\"layers\":" << config.num_hidden_layers
                  << "}" << std::endl;

        executor.reset(0);
        std::vector<std::int32_t> generated;
        const auto wall_start = Clock::now();
        const auto prefill_start = Clock::now();
        executor.forward(0, prompt, 1);
        device.synchronize();
        const double prefill_seconds = seconds(prefill_start, Clock::now());
        auto logits = last_logits(executor);
        if (!logits_file.empty()) {
            std::ofstream out(logits_file, std::ios::binary);
            if (!out) { throw std::runtime_error("cannot write " + logits_file); }
            out.write(reinterpret_cast<const char*>(logits.data()),
                      std::streamsize(logits.size() * sizeof(float)));
        }
        std::mt19937_64 rng(seed);
        if (max_new > 0) {
            std::int32_t next = sample_token(logits, temperature, top_k, top_p, rng);
            generated.push_back(next);
        }
        double decode_seconds = 0.0;
        while (int(generated.size()) < max_new && generated.back() != stop_id) {
            const std::int32_t token = generated.back();
            const auto step_start    = Clock::now();
            executor.forward(0, std::span<const std::int32_t>(&token, 1), 1);
            device.synchronize();
            decode_seconds += seconds(step_start, Clock::now());
            logits = last_logits(executor);
            const std::int32_t next = sample_token(logits, temperature, top_k, top_p, rng);
            generated.push_back(next);
        }
        const double wall_seconds = seconds(wall_start, Clock::now());
        if (!tokens_file.empty()) {
            std::ofstream out(tokens_file);
            for (std::size_t i = 0; i < generated.size(); ++i) {
                out << (i ? " " : "") << generated[i];
            }
            out << "\n";
        }
        const auto stats = executor.expert_stats();
        const int decoded = int(generated.size()) > 0 ? int(generated.size()) - 1 : 0;
        std::cout << "{\"event\":\"generated\",\"prompt_tokens\":" << prompt.size()
                  << ",\"prefill_seconds\":" << prefill_seconds
                  << ",\"prefill_tokens_per_second\":"
                  << (prefill_seconds > 0 ? double(prompt.size()) / prefill_seconds : 0.0)
                  << ",\"generated\":" << generated.size()
                  << ",\"decode_steps\":" << decoded
                  << ",\"decode_seconds\":" << decode_seconds
                  << ",\"decode_tokens_per_second\":"
                  << (decode_seconds > 0 ? double(decoded) / decode_seconds : 0.0)
                  << ",\"wall_seconds\":" << wall_seconds
                  << ",\"expert_requests\":" << stats.requests
                  << ",\"expert_routes\":" << stats.routes
                  << ",\"expert_hits\":" << stats.hits
                  << ",\"expert_misses\":" << stats.misses
                  << ",\"expert_pair_hits\":" << stats.pair_hits
                  << ",\"expert_pairs\":" << stats.pairs
                  << ",\"expert_read_bytes\":" << stats.read_bytes
                  << ",\"expert_copied_bytes\":" << stats.copied_bytes
                  << ",\"expert_admissions\":" << stats.admissions
                  << ",\"expert_evictions\":" << stats.evictions
                  << ",\"tokens\":[";
        for (std::size_t i = 0; i < generated.size(); ++i) {
            std::cout << (i ? "," : "") << generated[i];
        }
        std::cout << "]}" << std::endl;
        executor.check_experts();
    } catch (const std::exception& error) {
        std::cerr << "ninfer-infix: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
