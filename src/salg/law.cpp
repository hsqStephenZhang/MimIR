#include "salg/law.h"

#include <algorithm>
#include <array>

namespace salg::law {

namespace {
// The plugin sched numbers the laws in this order (`sched.laws`).
const std::array<Law, 10>& table() {
    static const std::array<Law, 10> laws{{
        {"reassoc(+)", "AM.SemiringMerge.StateMerge.splitK_eq_foldl", {}},
        {"reassoc(max)", "AM.SemiringMerge.StateMerge.splitK_eq_foldl", {}},
        {"fma", "", {"the contract accepts fused rounding"}},
        {"online_softmax",
         "AM.SemiringMerge.flashAttention_rolling_eq_twoPass",
         {"the scale of a step is uniform over the lanes a split leaves unfolded"}},
        {"welford", "AM.SemiringMerge.welford_rolling_eq_twoPass", {}},
        {"flash_decoding_merge", "AM.SemiringMerge.flashDecoding_splitK_eq_twoPass", {}},
        {"matmul_assoc",
         "",
         {"no nonlinear operator between the products", "the contract accepts moved rounding points"}},
        {"linear_attn_chunk_scan", "", {"the decay gate is given for gated variants (GLA, Mamba-2 SSD)"}},
        {"split_lanes",
         "Sched.Merge.rfactor",
         {"the combiner is associative and commutative", "folded where the accumulators leave their scope"}},
        {"distrib", "", {"the contract accepts moved rounding points"}},
    }};
    return laws;
}
} // namespace

std::span<const Law> library() { return table(); }

std::optional<Law> find(std::string_view name) {
    auto it = std::ranges::find(table(), name, &Law::name);
    if (it == table().end()) return std::nullopt;
    return *it;
}

bool Contract::allows(std::string_view law) const { return std::ranges::find(allow, law) != allow.end(); }

bool Contract::allows_atomic(std::string_view op) const {
    return std::ranges::find(atomic_reduce, op) != atomic_reduce.end();
}

std::vector<std::string> Contract::unknown() const {
    std::vector<std::string> out;
    for (const auto& l : allow)
        if (!find(l)) out.push_back(l);
    return out;
}

} // namespace salg::law
