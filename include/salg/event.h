#pragma once

#include <cstddef>

#include <optional>
#include <utility>
#include <vector>

/// A3, events and ownership of design 09 §3.3 and §3.6: when a buffer becomes visible and is released, and whether
/// waiting can make progress.
namespace salg::event {

using Id = size_t;

/// An asynchronous atom issues and completes; a synchronous one does both at once.
enum class Kind { Issue, Complete, Arrive, Wait };

struct Event {
    Kind kind   = Kind::Issue;
    size_t who  = 0;
    size_t step = 0;
};

/// Events with a happens-before relation over one unrolled, bounded window of the pipeline.
class Graph {
public:
    Id add(Event e);
    void order(Id before, Id after);
    const Event& operator[](Id id) const { return events_[id]; }
    size_t size() const { return events_.size(); }
    bool happens_before(Id a, Id b) const;
    /// A topological order, or nothing if the relation has a cycle: then the waits deadlock.
    std::optional<std::vector<Id>> topo() const;

private:
    std::vector<Event> events_;
    std::vector<std::vector<Id>> succs_;
};

/// A buffer is live from the event that makes its producer's writes visible to the events that release its last
/// readers. Without releases it stays live to the end of the window.
struct Live {
    Id from = 0;
    std::vector<Id> until;
};

/// Whether two buffers may share storage: every release of one happens before the other becomes visible, or the
/// reverse.
bool disjoint(const Graph& g, const Live& x, const Live& y);

/// The progress obligation of 09 §3.6: acyclic waits, bounded channel credits returned, determined barrier participants
/// (P4).
bool progress(const Graph& g);

} // namespace salg::event
