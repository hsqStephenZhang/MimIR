#include "salg/event.h"

#include <algorithm>
#include <stdexcept>

namespace salg::event {

Id Graph::add(Event e) {
    events_.push_back(e);
    succs_.emplace_back();
    return events_.size() - 1;
}

void Graph::order(Id before, Id after) { succs_[before].push_back(after); }

bool Graph::happens_before(Id a, Id b) const {
    std::vector<bool> seen(size());
    std::vector<Id> work{a};
    while (!work.empty()) {
        Id e = work.back();
        work.pop_back();
        for (Id s : succs_[e]) {
            if (s == b) return true;
            if (!seen[s]) seen[s] = true, work.push_back(s);
        }
    }
    return false;
}

std::optional<std::vector<Id>> Graph::topo() const {
    std::vector<size_t> preds(size());
    for (const auto& ss : succs_)
        for (Id s : ss)
            ++preds[s];
    std::vector<Id> ready, order;
    for (Id e = 0; e < size(); ++e)
        if (preds[e] == 0) ready.push_back(e);
    while (!ready.empty()) {
        Id e = ready.back();
        ready.pop_back();
        order.push_back(e);
        for (Id s : succs_[e])
            if (--preds[s] == 0) ready.push_back(s);
    }
    if (order.size() != size()) return std::nullopt;
    return order;
}

bool disjoint(const Graph& g, const Live& x, const Live& y) {
    auto before = [&](const Live& a, const Live& b) {
        return !a.until.empty() && std::ranges::all_of(a.until, [&](Id u) { return g.happens_before(u, b.from); });
    };
    return before(x, y) || before(y, x);
}

bool progress(const Graph&) { throw std::logic_error("salg::event::progress: waits, credits and participants (P4)"); }

} // namespace salg::event
