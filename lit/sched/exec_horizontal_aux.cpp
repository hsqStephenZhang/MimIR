#include <cmath>

#include <algorithm>
#include <array>
#include <limits>

extern "C" void horizontal(float*);

int main() {
    constexpr int rows = 5, cols = 17, n = rows * cols;
    for (int pos = 0; pos < cols; ++pos) {
        std::array<float, n + 2 * rows> arena{};
        for (int i = 0; i < n; ++i)
            arena[i] = float(i % cols - 4);
        arena[pos]            = std::numeric_limits<float>::quiet_NaN();
        arena[cols + pos]     = std::numeric_limits<float>::infinity();
        arena[2 * cols + pos] = -std::numeric_limits<float>::infinity();
        std::fill_n(arena.begin() + 3 * cols, cols, -0.f);
        auto input = arena;
        horizontal(arena.data());
        for (int r = 0; r < rows; ++r) {
            float sum = 0, maximum = 0;
            for (int j = 0; j < cols; ++j) {
                float x = std::max(input[r * cols + j], 0.f);
                sum += x;
                maximum = std::max(x, maximum);
            }
            float a = arena[n + r], b = arena[n + rows + r];
            if (r == 0) {
                if (!std::isnan(a) || !std::isnan(b)) return 1;
            } else if (a != sum || b != maximum)
                return 2;
        }
    }
}
