// Q6_K: baseline vs best plain static-K vs staged, T=1..8
template <int T, int KS>
static void add_q6(std::vector<Variant>& v) {
    using D = vec::Decoder<GGML_TYPE_Q6_K>;
    constexpr auto Q = GGML_TYPE_Q6_K;
    char nm[96];
#define ADDP(R, W, G) snprintf(nm, sizeof nm, "plain ks%d r%d w%d g%d", KS, R, W, G); v.push_back({nm, direct<Q, T, KS, R, D, W>(G)})
#define ADDS(R, W, G) snprintf(nm, sizeof nm, "STAGED ks%d r%d w%d g%d", KS, R, W, G); v.push_back({nm, staged<Q, T, KS, R, W>(G)})
    ADDP(2, 4, 0); ADDP(4, 4, 0);
    ADDS(2, 4, 0); ADDS(2, 2, 0); ADDS(2, 1, 0); ADDS(2, 4, 70); ADDS(1, 4, 0); ADDS(4, 4, 0);
#undef ADDP
#undef ADDS
}
template <int T>
static std::vector<Variant> variants_t(ggml_type type, int rows, int k) {
    std::vector<Variant> v;
    if (type == GGML_TYPE_Q6_K) {
        using D = vec::Decoder<GGML_TYPE_Q6_K>;
        v.push_back({"base(library ks0 r2 w4)", library<GGML_TYPE_Q6_K, T, 0, 2, D, 4>()});
        if (T == 1) v.push_back({"FLOOR plain stream read g210", floor_variant()});
        if (k == 2560) add_q6<T, 2560>(v);
        else if (k == 5120) add_q6<T, 5120>(v);
        else add_q6<T, 0>(v);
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
