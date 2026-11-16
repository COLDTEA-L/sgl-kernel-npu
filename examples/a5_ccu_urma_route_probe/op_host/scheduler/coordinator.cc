#include "scheduler.h"
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <poll.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>

namespace a5sched {
namespace {
struct Direct { std::string a, b; ResourceId forward, reverse; };
struct Job {
    std::string name;
    Plan plan;
    std::vector<Direct> direct;
    std::vector<int> clients;
    int selected = -1;
};
struct Client { int fd; int job = -1, rank = -1; std::string input, output; bool closed = false; };
void Require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
void Nonblocking(int fd) { Require(fcntl(fd, F_SETFL, O_NONBLOCK) >= 0, "fcntl failed"); }
void End(std::istringstream &line) { std::string extra; Require(!(line >> extra), "extra protocol fields"); }
std::vector<uint32_t> Ids(const std::string &value) {
    std::vector<uint32_t> result;
    if (value == "-") return result;
    std::istringstream fields(value); std::string item;
    while (std::getline(fields, item, ',')) {
        Require(!item.empty() && item.find_first_not_of("0123456789") == std::string::npos, "invalid resource ID");
        const auto n = std::stoull(item); Require(n <= UINT32_MAX, "resource ID overflow");
        result.push_back(static_cast<uint32_t>(n));
    }
    return result;
}
std::string Array(const std::vector<uint32_t> &ids) {
    std::ostringstream out; out << '[';
    for (size_t i = 0; i < ids.size(); ++i) out << (i ? "," : "") << ids[i];
    return out.str() + ']';
}
class Server {
    int listener_ = -1;
    std::string socket_;
    std::vector<Client> clients_;
    std::vector<Job> jobs_;
    std::vector<std::string> resourceNames_;
    std::unique_ptr<Scheduler> scheduler_;
    std::ofstream events_, metrics_;
    uint64_t iterations_ = 0, completed_ = 0;
    bool cohort_ = false, overlap_ = false, requireDisjoint_ = false;
    size_t registered_ = 0, expected_ = 0;
    uint64_t deadline_;
public:
    Server(const std::string &plan, const std::string &socket, const std::string &events,
           const std::string &metrics, unsigned timeout) : socket_(socket), events_(events), metrics_(metrics),
           deadline_(NowNs() + uint64_t(timeout) * 1000000000ULL) {
        Require(events_.good() && metrics_.good(), "cannot open coordinator logs");
        std::ifstream file(plan); Require(file.good(), "cannot open coordinator plan");
        std::string raw;
        while (std::getline(file, raw)) {
            std::istringstream line(raw); std::string type; line >> type;
            if (type.empty()) continue;
            if (type == "RUN") {
                unsigned overlap, cohort, disjoint;
                Require(bool(line >> iterations_ >> overlap >> cohort >> disjoint) && iterations_ > 0, "invalid RUN");
                overlap_ = overlap; cohort_ = cohort; requireDisjoint_ = disjoint;
            } else if (type == "RESOURCE") {
                size_t id; std::string name;
                Require(bool(line >> id >> name) && id == resourceNames_.size(), "invalid RESOURCE");
                Require(name.find('"') == std::string::npos, "invalid resource name"); resourceNames_.push_back(name);
            } else if (type == "JOB") {
                size_t id; Job j; unsigned paths; uint64_t bytes; int selected; std::string ids;
                Require(bool(line >> id >> j.name >> j.plan.ranks >> paths >> bytes >> selected >> ids) && id == jobs_.size(), "invalid JOB");
                Require(j.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos,
                        "invalid job name");
                Require(j.plan.ranks == 2, "puncture adapter requires two ranks; core accepts N ranks");
                j.plan.split = Split(bytes, paths, selected); j.plan.resources = Ids(ids);
                j.clients.assign(j.plan.ranks, -1); expected_ += j.plan.ranks; jobs_.push_back(std::move(j));
            } else if (type == "DIRECT") {
                size_t job; Direct d;
                Require(bool(line >> job >> d.a >> d.b >> d.forward >> d.reverse) && job < jobs_.size(), "invalid DIRECT");
                Require(d.forward < resourceNames_.size() && d.reverse < resourceNames_.size(), "invalid direct resource");
                jobs_[job].direct.push_back(d);
            } else throw std::runtime_error("unknown plan line");
            End(line);
        }
        Require(iterations_ && !jobs_.empty(), "empty coordinator plan");
        sockaddr_un address{}; address.sun_family = AF_UNIX;
        Require(socket.size() < sizeof(address.sun_path), "socket pathname too long");
        std::strcpy(address.sun_path, socket.c_str());
        listener_ = ::socket(AF_UNIX, SOCK_STREAM, 0); Require(listener_ >= 0, "socket failed");
        Require(bind(listener_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0, "bind failed");
        Require(chmod(socket.c_str(), 0600) == 0 && listen(listener_, 64) == 0, "listen failed"); Nonblocking(listener_);
        std::cout << "CPP_SCHEDULER_LISTENING " << socket << std::endl;
    }
    ~Server() {
        for (auto &c : clients_) if (!c.closed) close(c.fd);
        if (listener_ >= 0) close(listener_);
        unlink(socket_.c_str());
    }
    void Queue(int id, const std::string &message) { clients_.at(id).output += message + '\n'; }
    void EventReceived(const Event &e) {
        const auto &t = e.task; const auto &job = jobs_[t.key.first];
        events_ << "{\"event\":\"" << e.type << "\",\"ns\":" << NowNs()
                << ",\"job\":\"" << job.name << "\",\"iteration\":" << t.key.second / 2
                << ",\"op\":" << t.key.second % 2 << ",\"ticket\":" << t.ticket;
        if (e.rank >= 0) events_ << ",\"rank\":" << e.rank << ",\"release_to_done_ns\":" << e.elapsed;
        if (std::string(e.type) == "GRANT" || std::string(e.type) == "RELEASE")
            events_ << ",\"resources\":" << Array(job.plan.resources);
        events_ << "}\n"; // buffered C++ logging, no Python in event path
        if (std::string(e.type) == "GRANT") {
            std::ostringstream message; message << "GO " << t.ticket << ' ' << job.plan.split.size();
            for (auto bytes : job.plan.split) message << ' ' << bytes;
            for (int client : job.clients) Queue(client, message.str());
        }
        if (std::string(e.type) == "RELEASE") {
            ++completed_;
            metrics_ << "{\"job\":\"" << job.name << "\",\"iteration\":" << t.key.second / 2
                     << ",\"op\":" << t.key.second % 2 << ",\"ticket\":" << t.ticket
                     << ",\"first_ns\":" << t.first << ",\"end_ns\":" << t.ended
                     << ",\"arrival_skew_ns\":" << t.ready - t.first
                     << ",\"cohort_wait_ns\":" << t.admitted - t.ready
                     << ",\"resource_wait_ns\":" << t.granted - t.admitted
                     << ",\"reservation_ns\":" << t.ended - t.granted
                     << ",\"ready_to_done_ns\":" << t.ended - t.ready
                     << ",\"blocked\":" << (t.blocked ? "true" : "false") << "}\n";
        }
    }
    void Start() {
        std::vector<Plan> plans;
        for (auto &j : jobs_) {
            Require(j.selected >= 0, "SDK direct not registered");
            const auto &d = j.direct[j.selected];
            j.plan.resources.push_back(d.forward); j.plan.resources.push_back(d.reverse);
            std::sort(j.plan.resources.begin(), j.plan.resources.end());
            j.plan.resources.erase(std::unique(j.plan.resources.begin(), j.plan.resources.end()), j.plan.resources.end());
            events_ << "{\"event\":\"SDK_DIRECT\",\"job\":\"" << j.name << "\",\"forward\":"
                    << d.forward << ",\"reverse\":" << d.reverse << ",\"src_eid\":\"" << d.a
                    << "\",\"dst_eid\":\"" << d.b << "\"}\n";
            if (requireDisjoint_) for (const auto &p : plans) {
                std::vector<uint32_t> shared;
                std::set_intersection(p.resources.begin(), p.resources.end(), j.plan.resources.begin(), j.plan.resources.end(), std::back_inserter(shared));
                Require(shared.empty(), "SDK direct overlaps disjoint plan");
            }
            plans.push_back(j.plan);
        }
        scheduler_.reset(new Scheduler(std::move(plans), resourceNames_.size(), cohort_,
            [this](const Key &, bool) { return overlap_ ? Decision::AllowOverlap : Decision::WaitForResources; },
            [this](const Event &e) { EventReceived(e); }, NowNs));
        for (size_t i = 0; i < clients_.size(); ++i) Queue(static_cast<int>(i), "OK");
    }
    void Message(size_t id, const std::string &raw) {
        auto &c = clients_[id]; std::istringstream line(raw); std::string type; line >> type;
        if (c.job < 0) {
            std::string name, a, b; unsigned rank;
            Require(type == "HELLO2" && bool(line >> name >> rank >> a >> b), "expected HELLO2 with actual SDK direct endpoints"); End(line);
            auto it = std::find_if(jobs_.begin(), jobs_.end(), [&name](const Job &j) { return j.name == name; });
            Require(it != jobs_.end() && rank < it->plan.ranks && it->clients[rank] == -1, "unknown/duplicate worker");
            if (rank == 1) std::swap(a, b);
            int selected = -1;
            for (size_t n = 0; n < it->direct.size(); ++n) if (it->direct[n].a == a && it->direct[n].b == b) {
                Require(selected == -1, "ambiguous physical direct EIDs"); selected = static_cast<int>(n);
            }
            Require(selected >= 0, "SDK direct endpoints absent from verified topology/EID bindings");
            Require(it->selected == -1 || it->selected == selected, "ranks disagree on SDK direct route");
            it->selected = selected; c.job = static_cast<int>(it - jobs_.begin()); c.rank = rank;
            it->clients[rank] = static_cast<int>(id);
            if (++registered_ == expected_) Start();
            return;
        }
        Require(bool(scheduler_), "worker sent event before registration barrier");
        uint64_t iteration, op;
        Require(bool(line >> iteration >> op) && iteration < iterations_ && op < 2, "invalid sequence");
        const uint64_t seq = 2 * iteration + op;
        if (type == "ARRIVED") { End(line); scheduler_->Arrive(c.job, c.rank, seq); }
        else if (type == "DONE") {
            uint64_t ticket, elapsed; Require(bool(line >> ticket >> elapsed), "invalid DONE"); End(line);
            scheduler_->Done(c.job, c.rank, seq, ticket, elapsed); Queue(static_cast<int>(id), "ACK");
            const Key key{static_cast<uint32_t>(c.job), seq};
            if (scheduler_->Get(key).state == State::Done) scheduler_->Retire(key);
        } else throw std::runtime_error("unknown message");
    }
    void Run() {
        while (true) {
            Require(NowNs() < deadline_, "coordinator timeout; no forced resource release");
            std::vector<pollfd> fds{{listener_, POLLIN, 0}};
            bool allClosed = !clients_.empty();
            for (const auto &c : clients_) {
                fds.push_back({c.closed ? -1 : c.fd, static_cast<short>(POLLIN | (c.output.empty() ? 0 : POLLOUT)), 0});
                allClosed = allClosed && c.closed;
            }
            if (completed_ == jobs_.size() * iterations_ * 2 && allClosed) break;
            int result = poll(fds.data(), fds.size(), 100);
            if (result < 0 && errno == EINTR) continue;
            Require(result >= 0, "poll failed");
            if (fds[0].revents & POLLIN) {
                int fd = accept(listener_, nullptr, nullptr); Require(fd >= 0, "accept failed");
                Nonblocking(fd); Client c; c.fd = fd; clients_.push_back(std::move(c));
            }
            for (size_t n = 1; n < fds.size(); ++n) {
                auto &c = clients_[n - 1]; if (c.closed) continue;
                Require(!(fds[n].revents & (POLLERR | POLLNVAL)), "worker socket error");
                if (fds[n].revents & (POLLIN | POLLHUP)) {
                    char buffer[4096]; const auto got = recv(c.fd, buffer, sizeof(buffer), 0);
                    if (got == 0) {
                        Require(scheduler_ && c.job >= 0 && scheduler_->Next(c.job, c.rank) == iterations_ * 2 && c.output.empty(),
                                "worker disconnected before complete DONE/ACK; reservations retained");
                        close(c.fd); c.closed = true; continue;
                    }
                    if (got < 0) Require(errno == EAGAIN || errno == EINTR, "receive failed");
                    if (got > 0) {
                        c.input.append(buffer, static_cast<size_t>(got)); Require(c.input.size() <= 4096, "oversized message");
                        size_t pos;
                        while ((pos = c.input.find('\n')) != std::string::npos) {
                            const auto message = c.input.substr(0, pos); c.input.erase(0, pos + 1); Message(n - 1, message);
                        }
                    }
                }
                if (fds[n].revents & POLLOUT && !c.output.empty()) {
                    const auto sent = send(c.fd, c.output.data(), c.output.size(), MSG_NOSIGNAL);
                    if (sent < 0) Require(errno == EAGAIN || errno == EINTR, "send failed");
                    if (sent > 0) c.output.erase(0, static_cast<size_t>(sent));
                }
            }
        }
        events_.flush(); metrics_.flush();
        Require(events_.good() && metrics_.good(), "coordinator log write failed");
        std::cout << "CPP_SCHEDULER_PASS collectives=" << completed_ << std::endl;
    }
};
}
int RunCoordinator(const std::string &plan, const std::string &socket, const std::string &events,
                   const std::string &metrics, unsigned timeout) {
    try { Server server(plan, socket, events, metrics, timeout); server.Run(); return 0; }
    catch (const std::exception &e) { std::cerr << "CPP_SCHEDULER_FAIL " << e.what() << std::endl; return 1; }
}
}
