// staged shape sweep (Q6_K) for the head and the 5120x2560 products at T=1,2,7,8
template <int T, int KS>
static void add_q6(std::vector<Variant>& v) {
    constexpr auto Q = GGML_TYPE_Q6_K;
    char nm[96];
#define ADDS(R, W) snprintf(nm, sizeof nm, "STAGED ks%d r%d w%d g0", KS, R, W); v.push_back({nm, staged<Q, T, KS, R, W>(0)})
    ADDS(2, 1); ADDS(3, 1); ADDS(4, 1); ADDS(4, 2); ADDS(4, 4); ADDS(6, 1); ADDS(8, 1); ADDS(2, 2); ADDS(3, 2); ADDS(2, 4);
#undef ADDS
}
template <int T>
static std::vector<Variant> variants_t(ggml_type type, int rows, int k) {
    std::vector<Variant> v;
    if (type == GGML_TYPE_Q6_K) {
        using D = vec::Decoder<GGML_TYPE_Q6_K>;
        v.push_back({"base(library ks0 r2 w4)", library<GGML_TYPE_Q6_K, T, 0, 2, D, 4>()});
        if (k == 2560) add_q6<T, 2560>(v);
        else if (k == 5120) add_q6<T, 5120>(v);
    }
    return v;
}
static std::vector<Variant> variants_for(ggml_type type, int T, int rows, int k) {
    switch (T) {
    case 1: return variants_t<1>(type, rows, k);
    case 2: return variants_t<2>(type, rows, k);
    case 7: return variants_t<7>(type, rows, k);
    case 8: return variants_t<8>(type, rows, k);
    default: return {};
    }
}
