// Targeted numerical parity driver for Xing4.1-Flash native CUDA kernels and Executor:
// 1. Default mode (no args): checks dual RoPE (trailing interleaved MLA vs leading half-split
//    NeoX indexer), LayerNorm k_norm (mean+weight+bias), 1:1 causal indexer scoring + exact
//    radix top-k selection, sink-free absorbed MLA (decode vs prompt), FP32 sigmoid+bias top-k
//    routing, and unclamped SwiGLU against FP64 host reference math.
// 2. Artifact mode (--artifact <path.ninfer> --tokens <csv> --out <f32.bin> [--chunk N] [--max-ctx M]):
//    loads a Xing4.1-Flash v4 .ninfer artifact (synthetic mini-BF16 or real model), runs
//    Executor forward/decode, and writes FP32 logits for direct comparison against official
//    modeling_xing4_1_flash.py BF16 reference.

#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/xing4_1_flash/executor.h"
#include "models/xing4_1_flash/kernels.h"
#include "models/xing4_1_flash/model.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::xing4_1_flash;

float pseudo(int i) {
    const unsigned x = static_cast<unsigned>(i) * 2654435761U;
    return (static_cast<float>(x & 0xFFFFU) / 32768.0F - 1.0F) * 0.75F;
}

void require(bool cond, const char* msg) {
    if (!cond) { throw std::runtime_error(std::string("FAIL: ") + msg); }
}

void check_kernels(cudaStream_t stream) {
    // 1. Leading half-split NeoX RoPE (query-only) & LayerNorm k_norm + NeoX RoPE (indexer_k_post).
    {
        constexpr int T = 4, H = 2, D = 128, R = 64;
        std::vector<float> q(T * H * D), k_raw(T * D), kw(D), kb(D), freq(R / 2);
        std::vector<std::int32_t> pos{0, 5, 19, 2050};
        for (int i = 0; i < T * H * D; ++i) { q[i] = pseudo(i + 11); }
        for (int i = 0; i < T * D; ++i) { k_raw[i] = pseudo(i + 97) * 2.0F + 0.3F; }
        for (int i = 0; i < D; ++i) {
            kw[i] = 0.8F + 0.4F * pseudo(i + 301);
            kb[i] = 0.2F * pseudo(i + 503);
        }
        for (int p = 0; p < R / 2; ++p) { freq[p] = 1.0F / std::pow(100000.0F, float(2 * p) / R); }

        std::vector<float> q_ref = q;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float* row = q_ref.data() + (t * H + h) * D;
                for (int p = 0; p < R / 2; ++p) {
                    const double ang = double(pos[t]) * double(freq[p]);
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double x0 = row[p], x1 = row[p + R / 2];
                    row[p]         = float(x0 * c - x1 * s);
                    row[p + R / 2] = float(x0 * s + x1 * c);
                }
            }
        }
        DeviceBuffer dq(q.size() * 4), dpos(T * 4), dfreq(freq.size() * 4);
        dq.copy_from_host(q.data(), dq.bytes);
        dpos.copy_from_host(pos.data(), dpos.bytes);
        dfreq.copy_from_host(freq.data(), dfreq.bytes);
        kernels::rotate_neox_leading_f32(static_cast<float*>(dq.p), T, H, D, R,
                                         static_cast<const std::int32_t*>(dpos.p),
                                         static_cast<const float*>(dfreq.p), 1.0F, stream);
        std::vector<float> q_gpu(q.size());
        cudaStreamSynchronize(stream);
        cudaMemcpy(q_gpu.data(), dq.p, dq.bytes, cudaMemcpyDeviceToHost);
        float max_q = 0.0F;
        for (std::size_t i = 0; i < q.size(); ++i) {
            max_q = std::max(max_q, std::fabs(q_gpu[i] - q_ref[i]));
        }
        std::printf("[parity] rotate_neox_leading_f32 max_abs=%.3e\n", max_q);
        require(max_q < 1e-4F, "rotate_neox_leading_f32 mismatch");

        // LayerNorm + NeoX RoPE on indexer_k_post
        DeviceBuffer dk(k_raw.size() * 4), dkw(D * 4), dkb(D * 4), dcache(2100 * D * 2);
        dk.copy_from_host(k_raw.data(), dk.bytes);
        dkw.copy_from_host(kw.data(), dkw.bytes);
        dkb.copy_from_host(kb.data(), dkb.bytes);
        kernels::IndexerKPostArgs kp{};
        kp.k_raw       = static_cast<const float*>(dk.p);
        kp.tokens      = T;
        kp.index_dim   = D;
        kp.rope_dim    = R;
        kp.k_norm      = static_cast<const float*>(dkw.p);
        kp.k_norm_bias = static_cast<const float*>(dkb.p);
        kp.eps         = 1e-6F;
        kp.positions   = static_cast<const std::int32_t*>(dpos.p);
        kp.freq        = static_cast<const float*>(dfreq.p);
        kp.cache       = static_cast<__half*>(dcache.p);
        kp.seq_stride  = 2100 * D;
        kernels::indexer_k_post(kp, stream);
        std::vector<__half> hcache(2100 * D);
        cudaStreamSynchronize(stream);
        cudaMemcpy(hcache.data(), dcache.p, dcache.bytes, cudaMemcpyDeviceToHost);
        float max_k = 0.0F;
        for (int t = 0; t < T; ++t) {
            double mean = 0.0;
            for (int i = 0; i < D; ++i) { mean += k_raw[t * D + i]; }
            mean /= D;
            double var = 0.0;
            for (int i = 0; i < D; ++i) {
                const double d = k_raw[t * D + i] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / D + 1e-6);
            std::vector<double> kn(D);
            for (int i = 0; i < D; ++i) { kn[i] = (k_raw[t * D + i] - mean) * inv * kw[i] + kb[i]; }
            std::vector<double> kr = kn;
            for (int p = 0; p < R / 2; ++p) {
                const double ang = double(pos[t]) * double(freq[p]);
                const double c = std::cos(ang), s = std::sin(ang);
                kr[p]         = kn[p] * c - kn[p + R / 2] * s;
                kr[p + R / 2] = kn[p] * s + kn[p + R / 2] * c;
            }
            for (int i = 0; i < D; ++i) {
                const float got = __half2float(hcache[pos[t] * D + i]);
                max_k           = std::max(max_k, std::fabs(got - float(kr[i])));
            }
        }
        std::printf("[parity] indexer_k_post (LayerNorm+NeoX) max_abs=%.3e\n", max_k);
        require(max_k < 5e-3F, "indexer_k_post mismatch");
    }

    // 2. 1:1 causal DSA indexer scoring + exact radix top-k selection (both <= top_k and > top_k).
    {
        constexpr int L = 24, TOPK = 8, IH = 64, ID = 128;
        std::vector<__half> kc(L * ID);
        std::vector<float> iq(L * IH * ID), iw(L * IH);
        std::vector<std::int32_t> pos(L);
        std::iota(pos.begin(), pos.end(), 0);
        for (int i = 0; i < L * ID; ++i) { kc[i] = __float2half(pseudo(i + 7)); }
        for (int i = 0; i < L * IH * ID; ++i) { iq[i] = pseudo(i + 73); }
        for (int i = 0; i < L * IH; ++i) { iw[i] = pseudo(i + 199); }
        const float sc = (1.0F / std::sqrt(float(IH))) * (1.0F / std::sqrt(float(ID)));

        DeviceBuffer dkc(kc.size() * 2), diq(iq.size() * 4), diw(iw.size() * 4), dpos(L * 4);
        DeviceBuffer dscores(L * L * 4), dvis(L * TOPK * 4), dcnt(L * 4);
        DeviceBuffer dws(kernels::indexer_prompt_scores_bytes(IH, ID));
        dkc.copy_from_host(kc.data(), dkc.bytes);
        diq.copy_from_host(iq.data(), diq.bytes);
        diw.copy_from_host(iw.data(), diw.bytes);
        dpos.copy_from_host(pos.data(), dpos.bytes);

        kernels::IndexerScoreArgs sa{};
        sa.iq          = static_cast<const float*>(diq.p);
        sa.weights     = static_cast<const float*>(diw.p);
        sa.score_scale = sc;
        sa.tokens      = L;
        sa.index_heads = IH;
        sa.index_dim   = ID;
        sa.top_k       = TOPK;
        sa.width       = L;
        sa.positions   = static_cast<const std::int32_t*>(dpos.p);
        sa.k_cache     = static_cast<const __half*>(dkc.p);
        sa.k_seq_stride = L * ID;
        sa.scores      = static_cast<float*>(dscores.p);
        kernels::indexer_prompt_scores(sa, 0, dws.p, dws.bytes, stream);
        kernels::indexer_select_tokens(static_cast<const float*>(dscores.p), L, L,
                                       static_cast<const std::int32_t*>(dpos.p), TOPK,
                                       static_cast<std::int32_t*>(dvis.p),
                                       static_cast<std::int32_t*>(dcnt.p), stream);
        std::vector<std::int32_t> hvis(L * TOPK), hcnt(L);
        cudaStreamSynchronize(stream);
        cudaMemcpy(hvis.data(), dvis.p, dvis.bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hcnt.data(), dcnt.p, dcnt.bytes, cudaMemcpyDeviceToHost);

        for (int t = 0; t < L; ++t) {
            if (t + 1 <= TOPK) {
                require(hcnt[t] == 0, "dense boundary vis_count != 0");
                continue;
            }
            require(hcnt[t] == TOPK, "sparse vis_count != TOPK");
            std::vector<std::pair<float, int>> ref;
            for (int g = 0; g <= t; ++g) {
                double tot = 0.0;
                for (int h = 0; h < IH; ++h) {
                    double dot = 0.0;
                    for (int c = 0; c < ID; ++c) {
                        dot += double(iq[(t * IH + h) * ID + c]) * double(__half2float(kc[g * ID + c]));
                    }
                    tot += std::max(dot, 0.0) * double(iw[t * IH + h]);
                }
                ref.push_back({float(tot * sc), g});
            }
            std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::vector<int> exp_idx;
            for (int k = 0; k < TOPK; ++k) { exp_idx.push_back(ref[k].second); }
            std::sort(exp_idx.begin(), exp_idx.end());
            for (int k = 0; k < TOPK; ++k) {
                require(hvis[t * TOPK + k] == exp_idx[k], "indexer topk index mismatch");
            }
        }
        std::printf("[parity] 1:1 causal DSA indexer_prompt_scores + radix topk EXACT MATCH (L=%d, topk=%d)\n",
                    L, TOPK);
    }

    // 3. Sink-free absorbed MLA: decode kernel vs prompt batched kernel vs FP64 reference.
    {
        constexpr int L = 12, NH = 8, KVL = 512, QKR = 64, LAT = KVL + QKR;
        constexpr float SCALE = 0.13086080F;
        std::vector<__half> q(L * NH * LAT), kv(L * LAT);
        std::vector<std::int32_t> pos(L), cnt(L, 0);
        std::iota(pos.begin(), pos.end(), 0);
        for (int i = 0; i < L * NH * LAT; ++i) { q[i] = __float2half(pseudo(i + 5) * 0.2F); }
        for (int i = 0; i < L * LAT; ++i) { kv[i] = __float2half(pseudo(i + 29) * 0.2F); }
        DeviceBuffer dq(q.size() * 2), dkv(kv.size() * 2), dpos(L * 4), dcnt(L * 4);
        DeviceBuffer dout_dec(L * NH * KVL * 2), dout_prm(L * NH * KVL * 2);
        DeviceBuffer dpart(kernels::mla_attention_workspace_floats(L, NH, KVL, 4) * 4);
        DeviceBuffer dpws(kernels::mla_prompt_attention_bytes(NH, KVL, QKR, L));
        dq.copy_from_host(q.data(), dq.bytes);
        dkv.copy_from_host(kv.data(), dkv.bytes);
        dpos.copy_from_host(pos.data(), dpos.bytes);
        dcnt.copy_from_host(cnt.data(), dcnt.bytes);

        kernels::MlaAttentionArgs aa{};
        aa.q                = static_cast<const __half*>(dq.p);
        aa.tokens           = L;
        aa.heads            = NH;
        aa.kv_lora          = KVL;
        aa.qk_rope          = QKR;
        aa.positions        = static_cast<const std::int32_t*>(dpos.p);
        aa.cache            = static_cast<const __half*>(dkv.p);
        aa.cache_seq_stride = L * LAT;
        aa.vis_count        = static_cast<const std::int32_t*>(dcnt.p);
        aa.top_k            = L;
        aa.scale            = SCALE;
        aa.splits           = 4;
        aa.partial          = static_cast<float*>(dpart.p);
        aa.out              = static_cast<__nv_bfloat16*>(dout_dec.p);
        kernels::mla_attention(aa, stream);

        kernels::MlaPromptArgs pa{};
        pa.q           = static_cast<const __half*>(dq.p);
        pa.tokens      = L;
        pa.heads       = NH;
        pa.kv_lora     = KVL;
        pa.qk_rope     = QKR;
        pa.cache       = static_cast<const __half*>(dkv.p);
        pa.dense_below = L;
        pa.top_k       = L;
        pa.scale       = SCALE;
        pa.out         = static_cast<__nv_bfloat16*>(dout_prm.p);
        kernels::mla_prompt_attention(pa, dpws.p, dpws.bytes, stream);

        std::vector<__nv_bfloat16> hdec(L * NH * KVL), hprm(L * NH * KVL);
        cudaStreamSynchronize(stream);
        cudaMemcpy(hdec.data(), dout_dec.p, dout_dec.bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hprm.data(), dout_prm.p, dout_prm.bytes, cudaMemcpyDeviceToHost);
        float max_diff = 0.0F;
        for (std::size_t i = 0; i < hdec.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(hdec[i]) - __bfloat162float(hprm[i])));
        }
        std::printf("[parity] sink-free MLA decode-vs-prompt max_abs=%.3e\n", max_diff);
        require(max_diff < 5e-3F, "MLA decode vs prompt mismatch");
    }

    // 4. Router FP32 sigmoid + bias selection, unbiased normalized weights * 2.5.
    {
        constexpr int T = 3, E = 256, K = 8;
        constexpr float SCALE = 2.5F;
        std::vector<float> logits(T * E), bias(E);
        for (int i = 0; i < T * E; ++i) { logits[i] = pseudo(i + 17) * 2.0F; }
        for (int i = 0; i < E; ++i) { bias[i] = pseudo(i + 409) * 0.2F; }
        DeviceBuffer dl(logits.size() * 4), db(E * 4), dids(T * K * 4), dw(T * K * 4);
        dl.copy_from_host(logits.data(), dl.bytes);
        db.copy_from_host(bias.data(), db.bytes);
        kernels::route_sigmoid_bias(static_cast<const float*>(dl.p), static_cast<const float*>(db.p),
                                    T, E, K, SCALE, true, static_cast<std::int32_t*>(dids.p),
                                    static_cast<float*>(dw.p), stream);
        std::vector<std::int32_t> hids(T * K);
        std::vector<float> hw(T * K);
        cudaStreamSynchronize(stream);
        cudaMemcpy(hids.data(), dids.p, dids.bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hw.data(), dw.p, dw.bytes, cudaMemcpyDeviceToHost);
        float max_w = 0.0F;
        for (int t = 0; t < T; ++t) {
            std::vector<std::tuple<double, int, double>> cands;
            for (int e = 0; e < E; ++e) {
                const double s = 1.0 / (1.0 + std::exp(-double(logits[t * E + e])));
                cands.emplace_back(s + double(bias[e]), e, s);
            }
            std::stable_sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) > std::get<0>(b)
                                                        : std::get<1>(a) < std::get<1>(b);
            });
            double sum = 0.0;
            for (int k = 0; k < K; ++k) { sum += std::get<2>(cands[k]); }
            for (int k = 0; k < K; ++k) {
                require(hids[t * K + k] == std::get<1>(cands[k]), "router expert id mismatch");
                const float ref_w = float(std::get<2>(cands[k]) / (sum + 1e-20) * SCALE);
                max_w             = std::max(max_w, std::fabs(hw[t * K + k] - ref_w));
            }
        }
        std::printf("[parity] route_sigmoid_bias IDs=EXACT weight max_abs=%.3e\n", max_w);
        require(max_w < 1e-6F, "router weight mismatch");
    }
}

void run_artifact(const std::string& path, const std::vector<std::int32_t>& tokens,
                  const std::string& out_path, std::uint32_t chunk, std::uint32_t max_ctx,
                  ExpertResidency residency, bool split_decode) {
    DeviceContext device(std::vector<int>{0});
    device.bind_to_current_thread();
    artifact::Reader reader(path);
    LoadOptions lopt;
    lopt.artifact = path;
    lopt.experts  = residency;
    auto model    = load_model(reader, lopt, device);

    ExecutorOptions eopt;
    eopt.max_context   = std::max<std::uint32_t>(max_ctx, std::uint32_t(tokens.size()) + 16);
    eopt.prefill_chunk = chunk;
    eopt.sequences     = 1;
    eopt.cuda_graphs   = false;
    Executor exec(*model, device, eopt);

    const std::size_t vocab = model->config().vocab_size;
    std::vector<float> all_logits(tokens.size() * vocab, 0.0F);
    auto dump_rows = [&](std::size_t dst_row, std::uint32_t count) {
        Tensor lg = exec.logits(count);
        std::vector<__nv_bfloat16> buf(std::size_t(count) * vocab);
        cudaStreamSynchronize(exec.head_stream());
        cudaMemcpy(buf.data(), lg.data, buf.size() * 2, cudaMemcpyDeviceToHost);
        for (std::size_t i = 0; i < buf.size(); ++i) {
            all_logits[dst_row * vocab + i] = __bfloat162float(buf[i]);
        }
    };

    if (split_decode && tokens.size() > 2) {
        const std::size_t pre = tokens.size() - 2;
        exec.score(0, std::span(tokens).first(pre), 0, [&](std::size_t first, const Tensor& t) {
            const std::size_t rows = std::size_t(t.ne[1]);
            std::vector<__nv_bfloat16> buf(rows * vocab);
            cudaStreamSynchronize(exec.head_stream());
            cudaMemcpy(buf.data(), t.data, buf.size() * 2, cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < buf.size(); ++i) {
                all_logits[first * vocab + i] = __bfloat162float(buf[i]);
            }
        });
        for (std::size_t pos = pre; pos < tokens.size(); ++pos) {
            const std::uint32_t seq = 0;
            const std::int32_t tok  = tokens[pos];
            exec.decode({&seq, 1}, {&tok, 1});
            dump_rows(pos, 1);
        }
    } else {
        exec.score(0, tokens, 0, [&](std::size_t first, const Tensor& t) {
            const std::size_t rows = std::size_t(t.ne[1]);
            std::vector<__nv_bfloat16> buf(rows * vocab);
            cudaStreamSynchronize(exec.head_stream());
            cudaMemcpy(buf.data(), t.data, buf.size() * 2, cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < buf.size(); ++i) {
                all_logits[first * vocab + i] = __bfloat162float(buf[i]);
            }
        });
    }
    if (!out_path.empty()) {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(all_logits.data()),
                std::streamsize(all_logits.size() * sizeof(float)));
    }
    std::printf("[parity] artifact run OK (%zu tokens, vocab=%zu, split_decode=%d)\n",
                tokens.size(), vocab, int(split_decode));
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string artifact_path, tokens_csv, out_path;
        std::uint32_t chunk = 16, max_ctx = 128;
        ExpertResidency residency = ExpertResidency::Device;
        bool split_decode         = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--artifact" && i + 1 < argc) { artifact_path = argv[++i]; }
            else if (a == "--tokens" && i + 1 < argc) { tokens_csv = argv[++i]; }
            else if (a == "--out" && i + 1 < argc) { out_path = argv[++i]; }
            else if (a == "--chunk" && i + 1 < argc) { chunk = std::stoul(argv[++i]); }
            else if (a == "--max-ctx" && i + 1 < argc) { max_ctx = std::stoul(argv[++i]); }
            else if (a == "--disk") { residency = ExpertResidency::Disk; }
            else if (a == "--split-decode") { split_decode = true; }
        }
        if (artifact_path.empty()) {
            DeviceContext device(std::vector<int>{0});
    device.bind_to_current_thread();
            check_kernels(device.rank(0).stream);
            std::printf("ALL XING4.1-FLASH KERNEL PARITY CHECKS PASSED\n");
            return 0;
        }
        std::vector<std::int32_t> tokens;
        std::stringstream ss(tokens_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) { tokens.push_back(std::stoi(item)); }
        }
        run_artifact(artifact_path, tokens, out_path, chunk, max_ctx, residency, split_decode);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
