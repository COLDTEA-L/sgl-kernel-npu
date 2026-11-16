#ifndef A5_HOST_PATH_SCHEDULER_H
#define A5_HOST_PATH_SCHEDULER_H
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace a5sched {
using ResourceId = uint32_t;
using Key = std::pair<uint32_t, uint64_t>; // registered collective/job, replay/node sequence
enum class Decision { WaitForResources, AllowOverlap, DirectOnly };
// Extension point: a future predictor may choose a new plan here. DirectOnly
// deliberately fails until its alternate resource/metadata protocol is supplied.
using Policy = std::function<Decision(const Key &, bool)>;
struct Plan {
    uint32_t ranks = 0;
    std::vector<ResourceId> resources;
    std::vector<uint64_t> split; // identical forward/reverse partition
};
struct Task;
struct Waiter {
    Task *task = nullptr;
    ResourceId resource = 0;
    bool eligible = false;
    std::list<Waiter *>::iterator position;
};
enum class State { Arriving, Cohort, Waiting, Running, Done };
struct Task {
    Key key;
    uint64_t ticket = 0;
    State state = State::Arriving;
    std::vector<bool> arrived, done;
    uint32_t arrivals = 0, completions = 0, eligible = 0;
    bool blocked = false;
    uint64_t first = 0, ready = 0, admitted = 0, granted = 0, ended = 0;
    std::vector<Waiter> waiters;
};
struct Event {
    const char *type;
    const Task &task;
    int rank = -1;
    uint64_t elapsed = 0;
};
using Sink = std::function<void(const Event &)>;
using Clock = std::function<uint64_t()>;
class Scheduler {
public:
    Scheduler(std::vector<Plan> plans, size_t resourceCount, bool cohort,
              Policy policy, Sink sink, Clock clock);
    void Arrive(uint32_t job, uint32_t rank, uint64_t sequence);
    void Done(uint32_t job, uint32_t rank, uint64_t sequence, uint64_t ticket, uint64_t elapsed);
    // Called after the owner copied completion metrics. Stale messages are
    // still rejected by per-rank nextSequence, so storage need not grow forever.
    void Retire(Key key);
    const Task &Get(Key key) const { return *tasks_.at(key); }
    uint64_t Next(uint32_t job, uint32_t rank) const { return next_.at(job).at(rank); }
    uint32_t Occupancy(ResourceId resource) const { return resources_.at(resource).users; }
    size_t Active() const { return active_; }
private:
    struct Resource { uint32_t users = 0; std::list<Waiter *> queue; };
    std::vector<Plan> plans_;
    std::vector<Resource> resources_;
    std::vector<std::vector<uint64_t>> next_;
    std::map<Key, std::unique_ptr<Task>> tasks_;
    std::map<uint64_t, std::vector<Task *>> cohorts_;
    std::deque<Task *> runnable_;
    bool cohort_;
    Policy policy_;
    Sink sink_;
    Clock clock_;
    uint64_t ticket_ = 1;
    size_t active_ = 0;
    void Validate(uint32_t job, uint32_t rank) const;
    void Enqueue(Task &task);
    void Refresh(ResourceId resource);
    void Grant(Task &task);
    void Drain();
    void Emit(const char *type, const Task &task, int rank = -1, uint64_t elapsed = 0);
};
// Whole 4-byte elements, equal relay shares within one element; tails are
// deterministic and identical at both endpoints. No truncation for six relays.
std::vector<uint64_t> Split(uint64_t bytes, uint32_t paths, int selected = -1);
uint64_t NowNs();
// Reusable host-library entry point. The standalone executable is only a thin
// wrapper; an integration can host this on its own C++ coordinator thread.
int RunCoordinator(const std::string &plan, const std::string &socket,
                   const std::string &events, const std::string &metrics,
                   unsigned timeoutSeconds);
}
#endif
