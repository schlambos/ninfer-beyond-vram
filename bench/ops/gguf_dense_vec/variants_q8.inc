// Q8_0 drafter / shared-expert shapes at T=1..8: the routed (AlignedQ8, w1) launch against the Decoder<Q8_0> kernel the grouped single-product launch used
template <int T>
static std::vector<Variant> variants_t(ggml_type type, int rows, int k) {
    std::vector<Variant> v;
    if (type == GGML_TYPE_Q8_0) {
        using DQ = vec::Decoder<GGML_TYPE_Q8_0>;
        using AQ = vec::AlignedQ8;
        constexpr auto Q = GGML_TYPE_Q8_0;
        v.push_back({"base Decoder<Q8_0> r2 w4 (jobs single)", library<Q, T, 0, 2, DQ, 4>()});
        v.push_back({"aligned r2 w1 (route aligned_w1)", library<Q, T, 0, 2, AQ, 1>()});
        v.push_back({"aligned r2 w4", library<Q, T, 0, 2, AQ, 4>()});
        v.push_back({"aligned r4 w4", library<Q, T, 0, 4, AQ, 4>()});
        v.push_back({"aligned r2 w1 g0", direct<Q, T, 0, 2, AQ, 1>(0)});
        v.push_back({"aligned r2 w2 g0", direct<Q, T, 0, 2, AQ, 2>(0)});
        v.push_back({"aligned r4 w1 g0", direct<Q, T, 0, 4, AQ, 1>(0)});
        v.push_back({"aligned r4 w4 g0", direct<Q, T, 0, 4, AQ, 4>(0)});
        v.push_back({"aligned r1 w1 g0", direct<Q, T, 0, 1, AQ, 1>(0)});
    }
    return v;
}
static std::vector<Variant> variants_for(ggml_type type, int T, int rows, int k) {
    switch (T) {
    case 1: return variants_t<1>(type, rows, k);
    case 2: return variants_t<2>(type, rows, k);
    case 3: return variants_t<3>(type, rows, k);
    case 4: return variants_t<4>(type, rows, k);
    case 7: return variants_t<7>(type, rows, k);
    case 8: return variants_t<8>(type, rows, k);
    default: return {};
    }
}
