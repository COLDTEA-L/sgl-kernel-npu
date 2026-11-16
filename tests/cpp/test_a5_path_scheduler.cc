#include "../../examples/a5_ccu_urma_route_probe/op_host/scheduler/scheduler.h"
#include <cassert>
#include <algorithm>
#include <numeric>
#include <iostream>
using namespace a5sched;
template<class F> void Throws(F fn) { bool caught = false; try { fn(); } catch (const std::exception &) { caught = true; } assert(caught); }
struct Fixture {
    uint64_t time = 1;
    std::vector<Key> grants;
    Scheduler scheduler;
    Fixture(std::vector<Plan> plans, bool cohort = false, bool overlap = false)
        : scheduler(plans, 32, cohort,
            [overlap](const Key &, bool) { return overlap ? Decision::AllowOverlap : Decision::WaitForResources; },
            [this](const Event &e) { if (std::string(e.type) == "GRANT") grants.push_back(e.task.key); },
            [this] { return ++time; }) {}
    void Ready(uint32_t job, uint32_t ranks = 2, uint64_t seq = 0) {
        for (uint32_t r = 0; r < ranks; ++r) scheduler.Arrive(job, r, seq);
    }
    void Finish(uint32_t job, uint32_t ranks = 2, uint64_t seq = 0) {
        const auto ticket = scheduler.Get({job, seq}).ticket;
        for (uint32_t r = 0; r < ranks; ++r) scheduler.Done(job, r, seq, ticket, 10);
    }
};
Plan P(std::vector<ResourceId> ids, uint32_t ranks = 2) { Plan p; p.ranks = ranks; p.resources = std::move(ids); return p; }
int main() {
    { // opposite directions are different IDs, and never block each other
        Fixture f({P({0}), P({1})}); f.Ready(0); f.Ready(1);
        assert(f.scheduler.Active() == 2); f.Finish(0); assert(f.scheduler.Occupancy(1) == 1); f.Finish(1);
    }
    { // every rank ARRIVED, and every rank DONE, are mandatory
        Fixture f({P({0, 1}), P({1, 2})}); f.scheduler.Arrive(0, 0, 0);
        assert(f.grants.empty()); f.scheduler.Arrive(0, 1, 0); f.Ready(1);
        assert(f.grants.size() == 1); const auto ticket = f.scheduler.Get({0, 0}).ticket;
        f.scheduler.Done(0, 0, 0, ticket, 10); assert(f.grants.size() == 1);
        Throws([&] { f.scheduler.Done(0, 0, 0, ticket, 10); });
        Throws([&] { f.scheduler.Done(0, 1, 0, ticket + 1, 10); });
        f.scheduler.Done(0, 1, 0, ticket, 10); assert(f.grants.size() == 2); f.Finish(1);
    }
    { // multi-resource FIFO, no partial reservation, disjoint bypass
        Fixture f({P({0}), P({0, 1}), P({1}), P({2})});
        f.Ready(0); f.Ready(1); f.Ready(2); f.Ready(3);
        assert(f.scheduler.Occupancy(1) == 0 && f.scheduler.Active() == 2);
        f.Finish(0); assert(f.scheduler.Get({1, 0}).state == State::Running);
        assert(f.scheduler.Get({2, 0}).state == State::Waiting);
        f.Finish(1); f.Finish(2); f.Finish(3);
    }
    { // eight-rank aggregation, replay identity, retire without stale acceptance
        Fixture f({P({0}, 8)});
        for (uint64_t seq = 0; seq < 5; ++seq) {
            f.Ready(0, 8, seq); f.Finish(0, 8, seq); f.scheduler.Retire({0, seq});
            Throws([&] { f.scheduler.Done(0, 0, seq, 1, 0); });
            Throws([&] { f.scheduler.Arrive(0, 0, seq); });
        }
    }
    { Fixture f({P({0}), P({0})}, true); f.Ready(0); assert(f.grants.empty()); f.Ready(1);
      assert(f.grants.size() == 1); f.Finish(0); f.Finish(1); }
    { Fixture f({P({0}), P({0})}, false, true); f.Ready(0); f.Ready(1);
      assert(f.scheduler.Occupancy(0) == 2); f.Finish(0); assert(f.scheduler.Occupancy(0) == 1); f.Finish(1); }
    { Fixture f({P({0})}); Throws([&] { f.scheduler.Arrive(0, 0, 1); });
      f.scheduler.Arrive(0, 0, 0); Throws([&] { f.scheduler.Arrive(0, 0, 0); });
      assert(f.scheduler.Active() == 0); }
    for (uint32_t paths = 1; paths <= 7; ++paths) {
        auto split = Split(4096, paths);
        assert(std::accumulate(split.begin(), split.end(), uint64_t(0)) == 4096);
        for (auto n : split) assert(n % 4 == 0 && n > 0);
        if (paths > 1) { auto mm = std::minmax_element(split.begin() + 1, split.end()); assert(*mm.second - *mm.first <= 4); }
    }
    std::cout << "CPP_SCHEDULER_CORE_PASS\n";
}
