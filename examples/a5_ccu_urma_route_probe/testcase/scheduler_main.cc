#include "../op_host/scheduler/scheduler.h"
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 6) { std::cerr << "usage: a5_host_scheduler PLAN SOCKET EVENTS METRICS TIMEOUT_SECONDS\n"; return 2; }
    try { return a5sched::RunCoordinator(argv[1], argv[2], argv[3], argv[4], std::stoul(argv[5])); }
    catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 2; }
}
