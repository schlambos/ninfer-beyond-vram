#include "runtime/contract/sampling.h"

#include "models/qwen3_5/frontend/frontend.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool same_preset(const ninfer::SamplingPreset& actual, const ninfer::SamplingPreset& expected) {
    return actual.temperature == expected.temperature && actual.top_k == expected.top_k &&
           actual.top_p == expected.top_p && actual.min_p == expected.min_p &&
           actual.presence_penalty == expected.presence_penalty &&
           actual.frequency_penalty == expected.frequency_penalty;
}

bool throws_invalid(const auto& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}


} // namespace

int main() {
    using ninfer::models::Architecture;
    using ninfer::models::qwen3_5::default_sampling;
    int failures     = 0;
    const auto dense = default_sampling(Architecture::Qwen3_5);
    const auto moe   = default_sampling(Architecture::Qwen3_5Moe);

    const ninfer::SamplingPreset dense_thinking{
        .temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .min_p = 0.0F};
    const ninfer::SamplingPreset dense_non_thinking{
        .temperature      = 0.7F,
        .top_k            = 20,
        .top_p            = 0.8F,
        .min_p            = 0.0F,
        .presence_penalty = 1.5F,
    };
    const ninfer::SamplingPreset moe_thinking{
        .temperature      = 1.0F,
        .top_k            = 20,
        .top_p            = 0.95F,
        .min_p            = 0.0F,
        .presence_penalty = 1.5F,
    };

    failures +=
        check(same_preset(dense.thinking, dense_thinking), "Dense thinking defaults mismatch");
    failures += check(same_preset(dense.non_thinking, dense_non_thinking),
                      "Dense non-thinking defaults mismatch");
    failures += check(same_preset(moe.thinking, moe_thinking) &&
                          same_preset(moe.non_thinking, dense_non_thinking),
                      "MoE mode defaults mismatch");

    const ninfer::ResolvedSamplingParameters thinking = ninfer::runtime::resolve_sampling(
        dense, ninfer::SamplingMode::Thinking, ninfer::SamplingOverrides{});
    const ninfer::ResolvedSamplingParameters non_thinking = ninfer::runtime::resolve_sampling(
        dense, ninfer::SamplingMode::NonThinking, ninfer::SamplingOverrides{});
    failures += check(thinking.temperature == 1.0F && thinking.top_p == 0.95F &&
                          thinking.presence_penalty == 0.0F && thinking.seed == 0,
                      "omitted overrides did not select Dense thinking defaults");
    failures += check(non_thinking.temperature == 0.7F && non_thinking.top_p == 0.8F &&
                          non_thinking.presence_penalty == 1.5F,
                      "omitted overrides did not select Dense non-thinking defaults");

    ninfer::SamplingOverrides overrides;
    overrides.temperature       = 0.0F;
    overrides.top_k             = 0;
    overrides.top_p             = 0.0F;
    overrides.min_p             = 0.0F;
    overrides.presence_penalty  = 0.0F;
    overrides.frequency_penalty = -1.0F;
    overrides.seed              = 123;
    const ninfer::ResolvedSamplingParameters overridden =
        ninfer::runtime::resolve_sampling(dense, ninfer::SamplingMode::NonThinking, overrides);
    failures += check(overridden.temperature == 0.0F && overridden.top_k == 64 &&
                          overridden.top_p == 0.0F && overridden.presence_penalty == 0.0F &&
                          overridden.frequency_penalty == -1.0F && overridden.seed == 123,
                      "explicit zero sampling overrides were not normalized to the target cap");

    // Whether the client or the operator fixed the seed: an omitted seed and one the front end drew
    // at random are not fixed (DFlash2 rejection sampling takes those requests), an explicit one is,
    // also 0.
    {
        ninfer::SamplingOverrides seed;
        failures += check(!thinking.seed_fixed && thinking.seed == 0,
                          "an omitted seed counted as fixed");
        seed.seed = 0;
        failures += check(ninfer::runtime::resolve_sampling(dense, ninfer::SamplingMode::Thinking, seed).seed_fixed,
                          "an explicit seed 0 did not count as fixed");
        seed.seed = 99;
        auto resolved = ninfer::runtime::resolve_sampling(dense, ninfer::SamplingMode::Thinking, seed);
        failures += check(resolved.seed_fixed && resolved.seed == 99, "an explicit seed did not count as fixed");
        seed.seed_drawn = true;
        resolved        = ninfer::runtime::resolve_sampling(dense, ninfer::SamplingMode::Thinking, seed);
        failures += check(!resolved.seed_fixed && resolved.seed == 99,
                          "a seed the front end drew counted as fixed");
        failures += check(overridden.seed_fixed, "an overridden seed did not count as fixed");
    }

    overrides.top_k = 65;
    failures += check(throws_invalid([&] {
                          (void)ninfer::runtime::resolve_sampling(
                              dense, ninfer::SamplingMode::Thinking, overrides);
                      }),
                      "top_k beyond the executable candidate domain was accepted");
    overrides.top_k = 0;

    overrides.temperature = std::numeric_limits<float>::quiet_NaN();
    failures += check(throws_invalid([&] {
                          (void)ninfer::runtime::resolve_sampling(
                              dense, ninfer::SamplingMode::Thinking, overrides);
                      }),
                      "non-finite sampling override was accepted");

    // Every model's post-thinking preset is its thinking preset with temperature 0.2, also for the
    // families whose thinking and non-thinking presets are one.
    for (const Architecture architecture :
         {Architecture::Qwen3_5, Architecture::Qwen3_5Moe, Architecture::Qwen4Exp,
          Architecture::Gemma4, Architecture::Flint, Architecture::DeepSeekV41,
          Architecture::Inkling2}) {
        const auto defaults             = default_sampling(architecture);
        ninfer::SamplingPreset expected = defaults.thinking;
        expected.temperature            = 0.2F;
        failures += check(same_preset(defaults.post_thinking, expected),
                          "post-thinking preset is not the thinking preset at temperature 0.2");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
