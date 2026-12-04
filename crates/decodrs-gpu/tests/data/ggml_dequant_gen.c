// Build: gcc -O1 -I$REF/ggml/include ggml_dequant_gen.c -L$REF/build/bin -lggml-base -o gen
// Run:   LD_LIBRARY_PATH=$REF/build/bin ./gen ggml_dequant.bin   (REF = the reference llama.cpp checkout)
// Fixture for decodrs-gpu's qmat tests: random on-disk blocks of each format and
// what the reference's ggml dequantiser makes of them (bit-exact f32).
// File: repeated { u32 ggml_type, u32 n_weights, u32 n_bytes, bytes, f32[n_weights] }.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "ggml.h"
static uint64_t st = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (uint32_t)(st >> 11); }
static void put_f16(uint8_t *p, float lo, float span) {
    float v = lo + span * (rnd() % 10000) / 10000.0f;
    ggml_fp16_t h = ggml_fp32_to_fp16(v); memcpy(p, &h, 2);
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "wb");
    int types[] = {GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0,
                   GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS,
                   GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S};
    for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        int t = types[i];
        int64_t n = 1024; // 4 super-blocks
        size_t nb = ggml_row_size(t, n), bs = ggml_type_size(t), be = ggml_blck_size(t);
        uint8_t buf[8192]; float out[1024];
        for (size_t k = 0; k < nb; k++) buf[k] = (uint8_t)rnd();
        for (size_t b = 0; b < n / be; b++) {
            uint8_t *p = buf + b * bs;
            switch (t) {
            case GGML_TYPE_Q3_K: put_f16(p + 108, -0.02f, 0.04f); break;
            case GGML_TYPE_Q6_K: put_f16(p + 208, -0.002f, 0.004f); break;
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: put_f16(p, -0.01f, 0.02f); put_f16(p + 2, -0.01f, 0.02f); break;
            default: put_f16(p, -0.05f, 0.1f); break;
            }
        }
        ggml_get_type_traits(t)->to_float(buf, out, n);
        uint32_t hdr[3] = {(uint32_t)t, (uint32_t)n, (uint32_t)nb};
        fwrite(hdr, 4, 3, f); fwrite(buf, 1, nb, f); fwrite(out, 4, n, f);
    }
    fclose(f);
    return 0;
}
