#include <chrono>

#include <algorithm>
#include <numeric>
#include <random>

#include "exec.h"

using Kernel = void (*)(float*);
struct Entry {
    Kernel run;
    uint64_t steps, traffic, peak, stages;
    std::vector<double> samples;
    int reps = 1;
};
#include "entries.inc"

int main() {
    const auto n = cells();
    for (auto& e : entries)
        if (exec_agree("frontier", e.run, reference, outputs, n)) return 1;
    std::vector<float> arena(n);
    std::mt19937 rng(8237);
    for (auto& x : arena)
        x = std::uniform_real_distribution<float>(-1, 1)(rng);
    auto time_run = [&](Entry& e) {
        using Clock = std::chrono::steady_clock;
        auto begin  = Clock::now();
        for (int i = 0; i < e.reps; ++i)
            e.run(arena.data());
        return std::chrono::duration<double, std::nano>(Clock::now() - begin).count();
    };
    std::vector<size_t> order(std::size(entries));
    std::iota(order.begin(), order.end(), 0);
    for (auto& e : entries) {
        e.run(arena.data());
        while (time_run(e) < 500000 && e.reps < (1 << 20))
            e.reps *= 2;
    }
    for (int round = 0; round < 23; ++round) {
        std::shuffle(order.begin(), order.end(), rng);
        for (auto i : order) {
            auto& e = entries[i];
            auto t  = time_run(e) / e.reps;
            if (round >= 2) e.samples.push_back(t);
        }
    }
    for (auto& e : entries) {
        std::printf("%llu,%llu,%llu,%llu,%d", (unsigned long long)e.steps, (unsigned long long)e.traffic,
                    (unsigned long long)e.peak, (unsigned long long)e.stages, e.reps);
        for (auto ns : e.samples)
            std::printf(",%.3f", ns);
        std::puts("");
    }
}
