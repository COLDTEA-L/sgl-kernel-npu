#include "scheduler.h"
#include <algorithm>
#include <chrono>
#include <set>
namespace a5sched {
uint64_t NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::vector<uint64_t> Split(uint64_t bytes, uint32_t paths, int selected) {
    if (!paths || bytes % 4 || bytes < paths * 4ULL || selected < -1 || selected >= static_cast<int>(paths))
        throw std::runtime_error("invalid split");
    std::vector<uint64_t> result(paths, 0);
    if (selected >= 0 || paths == 1) { result[selected < 0 ? 0 : selected] = bytes; return result; }
    const uint64_t elements = bytes / 4;
    result[0] = (elements / 2) * 4;
    const uint64_t relay = elements - elements / 2;
    for (uint32_t p = 1; p < paths; ++p)
        result[p] = (relay / (paths - 1) + (p - 1 < relay % (paths - 1) ? 1 : 0)) * 4;
    return result;
}
Scheduler::Scheduler(std::vector<Plan> plans, size_t count, bool cohort, Policy policy, Sink sink, Clock clock)
    : plans_(std::move(plans)), resources_(count), cohort_(cohort), policy_(std::move(policy)),
      sink_(std::move(sink)), clock_(std::move(clock)) {
    if (plans_.empty() || !policy_ || !sink_ || !clock_) throw std::runtime_error("invalid scheduler setup");
    for (auto &p : plans_) {
        if (!p.ranks || p.resources.empty()) throw std::runtime_error("empty participants/resources");
        std::sort(p.resources.begin(), p.resources.end());
        p.resources.erase(std::unique(p.resources.begin(), p.resources.end()), p.resources.end());
        if (p.resources.back() >= count) throw std::runtime_error("unknown resource ID");
        next_.emplace_back(p.ranks, 0);
    }
}
void Scheduler::Validate(uint32_t job, uint32_t rank) const {
    if (job >= plans_.size() || rank >= plans_[job].ranks) throw std::runtime_error("unknown job/rank");
}
void Scheduler::Emit(const char *type, const Task &t, int rank, uint64_t elapsed) { sink_({type, t, rank, elapsed}); }
void Scheduler::Arrive(uint32_t job, uint32_t rank, uint64_t seq) {
    Validate(job, rank);
    if (next_[job][rank] != seq) throw std::runtime_error("out-of-order ARRIVED");
    Key key{job, seq};
    auto &ptr = tasks_[key];
    if (!ptr) {
        ptr.reset(new Task); ptr->key = key; ptr->first = clock_();
        ptr->arrived.resize(plans_[job].ranks); ptr->done.resize(plans_[job].ranks);
    }
    Task &t = *ptr;
    if (t.state != State::Arriving || t.arrived[rank]) throw std::runtime_error("duplicate ARRIVED");
    t.arrived[rank] = true; ++t.arrivals; Emit("ARRIVED", t, rank);
    if (t.arrivals == plans_[job].ranks) {
        t.ready = clock_(); t.state = State::Cohort; Emit("READY", t);
        if (cohort_) {
            auto &batch = cohorts_[seq]; batch.push_back(&t);
            if (batch.size() == plans_.size()) {
                // All enter queues before granting any, ensuring a common FIFO
                // order across every resource even for coincident arrivals.
                for (auto *item : batch) Enqueue(*item);
                cohorts_.erase(seq);
            }
        } else Enqueue(t);
    }
    Drain();
}
void Scheduler::Refresh(ResourceId id) {
    auto &r = resources_[id];
    if (r.queue.empty()) return;
    auto *w = r.queue.front();
    const bool eligible = r.users == 0;
    if (eligible == w->eligible) return;
    w->eligible = eligible;
    if (eligible) ++w->task->eligible; else --w->task->eligible;
    if (w->task->eligible == w->task->waiters.size()) runnable_.push_back(w->task);
}
void Scheduler::Enqueue(Task &t) {
    const auto &ids = plans_[t.key.first].resources;
    t.admitted = clock_();
    bool occupied = false;
    for (auto r : ids) occupied = occupied || resources_[r].users || !resources_[r].queue.empty();
    const auto decision = policy_(t.key, occupied);
    if (decision == Decision::DirectOnly)
        throw std::runtime_error("DirectOnly requires an alternate validated plan; not enabled in puncture");
    if (decision == Decision::AllowOverlap) { Grant(t); return; }
    t.state = State::Waiting;
    t.waiters.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        auto &w = t.waiters[i]; w.task = &t; w.resource = ids[i];
        auto &q = resources_[ids[i]].queue;
        w.position = q.insert(q.end(), &w);
    }
    for (auto r : ids) Refresh(r);
    if (t.eligible != ids.size()) { t.blocked = true; Emit("BLOCKED", t); }
}
void Scheduler::Grant(Task &t) {
    const auto &ids = plans_[t.key.first].resources;
    if (!t.waiters.empty() && t.eligible != ids.size()) throw std::runtime_error("grant before all resources ready");
    t.state = State::Running; t.ticket = ticket_++; t.granted = clock_(); ++active_;
    for (auto r : ids) ++resources_[r].users; // reserve BEFORE external GO
    for (auto &w : t.waiters) {
        auto &q = resources_[w.resource].queue;
        if (q.front() != &w) throw std::runtime_error("FIFO invariant");
        q.erase(w.position);
    }
    for (auto r : ids) Refresh(r);
    Emit("GRANT", t);
}
void Scheduler::Drain() {
    while (!runnable_.empty()) {
        Task *t = runnable_.front(); runnable_.pop_front();
        if (t->state == State::Waiting && t->eligible == t->waiters.size()) Grant(*t);
    }
}
void Scheduler::Done(uint32_t job, uint32_t rank, uint64_t seq, uint64_t ticket, uint64_t elapsed) {
    Validate(job, rank);
    auto found = tasks_.find({job, seq});
    if (found == tasks_.end()) throw std::runtime_error("unknown/stale DONE");
    Task &t = *found->second;
    if (next_[job][rank] != seq || t.state != State::Running || t.ticket != ticket || t.done[rank])
        throw std::runtime_error("duplicate/stale/ungranted DONE");
    t.done[rank] = true; ++t.completions; ++next_[job][rank]; Emit("DONE", t, rank, elapsed);
    if (t.completions == plans_[job].ranks) {
        t.state = State::Done; t.ended = clock_(); --active_;
        for (auto r : plans_[job].resources) {
            if (!resources_[r].users) throw std::runtime_error("resource accounting underflow");
            --resources_[r].users;
        }
        Emit("RELEASE", t);
        for (auto r : plans_[job].resources) Refresh(r);
        Drain();
    }
}
void Scheduler::Retire(Key key) {
    auto it = tasks_.find(key);
    if (it == tasks_.end() || it->second->state != State::Done) throw std::runtime_error("retire before all DONE");
    tasks_.erase(it);
}
}
