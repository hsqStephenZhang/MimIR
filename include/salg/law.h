#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

/// A4, contracts and laws of design 09 §3.2: a law is a named equation with checkable premises and the Lean proof that
/// backs it.
namespace salg::law {

struct Law {
    std::string name;
    /// The Lean declaration that proves it; empty while the proof is missing.
    std::string lean;
    std::vector<std::string> premises;
};

/// The laws in the library; `lift`, `rewrite` and `split` name them.
std::span<const Law> library();
std::optional<Law> find(std::string_view name);

/// The laws a specification allows, plus whether hardware atomic reductions may merge contributions.
struct Contract {
    std::vector<std::string> allow;
    std::vector<std::string> atomic_reduce;

    bool allows(std::string_view law) const;
    bool allows_atomic(std::string_view op) const;
    /// The laws it names that the library does not know.
    std::vector<std::string> unknown() const;
};

} // namespace salg::law
