#include "salg/law.h"

#include <algorithm>
#include <array>

namespace salg::law {

namespace {
const std::array<Law, 9>& table() {
    static const std::array<Law, 9> laws{{
        {"reassoc(+)", "", {}},
        {"reassoc(max)", "", {}},
        {"fma", "", {}},
        {"online_softmax", "", {"the scale of a step is uniform over the lanes a split leaves unfolded"}},
        {"welford", "", {}},
        {"flash_decoding_merge", "", {}},
        {"matmul_assoc",
         "",
         {"no nonlinear operator between the products", "the contract accepts moved rounding points"}},
        {"linear_attn_chunk_scan", "", {"the decay gate is given for gated variants (GLA, Mamba-2 SSD)"}},
        {"split_lanes",
         "",
         {"the combiner is associative and commutative", "folded where the accumulators leave their scope"}},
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
