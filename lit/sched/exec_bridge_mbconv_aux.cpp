#include <cstdlib>

#include "exec.h"

EXEC(e_block)
extern "C" void e_blocked(float*);
extern "C" float* old_block(const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*,
                            const float*);

int main() {
    int bad               = RUN(e_block);
    const uint64_t sz[16] = {8 * 12 * 12, 24 * 8, 24, 24, 24, 24, 24 * 25, 24, 24, 24, 24, 6 * 24, 6, 6, 6, 6},
                   out    = 6 * 6 * 6;
    std::vector<float> arena(e_block_cells());
    for (uint64_t i = 0; i != arena.size(); ++i)
        arena[i] = float(int((i * 2654435761u) % 2001) - 1000) / 1000;
    const float* p[16];
    uint64_t at = 0;
    for (int i = 0; i != 16; ++i) {
        p[i] = arena.data() + at;
        at += sz[i];
    }
    e_block(arena.data());
    auto y = old_block(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14],
                       p[15]);
    int differ = 0;
    for (uint64_t i = 0; i != out; ++i)
        if (!(std::fabs(y[i] - arena[at + i]) <= 2e-4f * std::fmax(1.f, std::fabs(y[i]))) && differ++ < 4)
            std::printf("old_block: cell %llu is %g, the new path gives %g\n", (unsigned long long)i, y[i],
                        arena[at + i]);
    auto blocked = arena;
    for (uint64_t i = 0; i != out; ++i)
        blocked[at + i] = 0;
    e_blocked(blocked.data());
    for (uint64_t i = 0; i != out; ++i)
        if (!(std::fabs(y[i] - blocked[at + i]) <= 2e-4f * std::fmax(1.f, std::fabs(y[i]))) && differ++ < 4)
            std::printf("old_block: cell %llu is %g, the channel-blocked schedule gives %g\n", (unsigned long long)i,
                        y[i], blocked[at + i]);
    std::free(y);
    return bad | (differ != 0);
}
