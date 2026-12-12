#include <cstdlib>

#include "exec.h"

EXEC(e_bias)
EXEC(e_mlp)
EXEC(e_soft)
EXEC(e_conv)
extern "C" {
float* old_conv(const float*, const float*, const float*);
float* old_soft(const float*);
float* old_bias(const float*, const float*, const float*);
float* old_mlp(const float*, const float*, const float*, const float*, const float*, const float*, const float*);
}

/// The inputs lie first in the arena, in the order of the parameters, and the result last.
static int same(const char* name, const std::vector<float>& arena, float* y, uint64_t n) {
    int differ = 0;
    auto mine  = arena.data() + arena.size() - n;
    for (uint64_t i = 0; i != n; ++i)
        if (!(std::fabs(y[i] - mine[i]) <= 2e-4f * std::fmax(1.f, std::fabs(y[i]))) && differ++ < 4)
            std::printf("%s: cell %llu is %g, the new path gives %g\n", name, (unsigned long long)i, y[i], mine[i]);
    std::free(y);
    return differ != 0;
}

static std::vector<float> filled(uint64_t cells) {
    std::vector<float> arena(cells);
    for (uint64_t i = 0; i != cells; ++i)
        arena[i] = float(int((i * 2654435761u) % 2001) - 1000) / 1000;
    return arena;
}

int main() {
    int bad  = RUN(e_bias) | RUN(e_mlp) | RUN(e_soft) | RUN(e_conv);
    auto one = filled(e_bias_cells());
    e_bias(one.data());
    auto a = one.data();
    bad |= same("old_bias", one, old_bias(a, a + 37 * 53, a + 37 * 53 + 53 * 29), 37 * 29);
    auto net = filled(e_mlp_cells());
    e_mlp(net.data());
    auto x = net.data(), w0 = x + 24 * 40, b0 = w0 + 36 * 40, w1 = b0 + 36, b1 = w1 + 28 * 36, w2 = b1 + 28,
         b2 = w2 + 12 * 28;
    bad |= same("old_mlp", net, old_mlp(x, w0, b0, w1, b1, w2, b2), 24 * 12);
    auto rows = filled(e_soft_cells());
    e_soft(rows.data());
    bad |= same("old_soft", rows, old_soft(rows.data()), 37 * 53);
    auto conv = filled(e_conv_cells());
    e_conv(conv.data());
    auto cx = conv.data();
    bad |= same("old_conv", conv, old_conv(cx, cx + 16 * 30 * 28, cx + 16 * 30 * 28 + 96 * 16), 96 * 30 * 28);
    return bad;
}
