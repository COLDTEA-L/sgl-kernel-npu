#include "demo.h"
#include <acl/acl.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/ccu/ccu_launch.h>
#include <hcomm/ccu/ccu_primitives.hpp>
#include <hcomm/ccu/ccu_res.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ccu = AscendC::ccu;
namespace {
void Check(long code, const char* where) {
    if (code) throw std::runtime_error(std::string(where) + " rc=" + std::to_string(code));
}
#define CHECK(x) Check(static_cast<long>(x), #x)
#define EMIT(x) do { auto rc = (x); if (rc != CcuResult::CCU_SUCCESS) return rc; } while (0)
void Phase(const char* name) { std::printf("PHASE %s\n", name); }
void Require(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }

struct Config {
    CcuVariableHandle vars;
    CcuEventHandle gate;
    demo::Mode mode;
    uint64_t source[demo::kPaths];
    uint64_t sourceToken;
    uint64_t output, outputToken;
};

CcuResult Worker(CcuKernelArg opaque) {
    const auto& cfg = *static_cast<const Config*>(opaque);
    ccu::Event gate(cfg.gate);
    ccu::Variable path(cfg.vars, demo::Path);
    ccu::Variable directBytes(cfg.vars, demo::DirectBytes);
    ccu::Variable relayBytes(cfg.vars, demo::RelayBytes);
    ccu::Variable epoch(cfg.vars, demo::Epoch);
    ccu::Variable seen(cfg.vars, demo::SeenPath);
    ccu::Variable done(cfg.vars, demo::Done);
    ccu::Variable ready(cfg.vars, demo::Ready);
    // An observable pre-gate instruction distinguishes gating from no scheduling.
    ready = 1;
    EMIT(ccu::EventWait(gate, 1));
    if (cfg.mode == demo::Gate) {
        seen = 1;
    } else {
        seen = uint64_t{0xffff};
        for (uint64_t p = 0; p < demo::kPaths; ++p) {
            CCU_IF(path == p) {
                seen = p;
                if (cfg.mode == demo::Copy) {
                    ccu::LocalAddr src, dst;
                    ccu::Event copied;
                    src.addr = cfg.source[0];
                    src.token = cfg.sourceToken;
                    dst.addr = cfg.output;
                    dst.token = cfg.outputToken;
                    CCU_IF(directBytes != 0) {
                        EMIT(ccu::LocalCopy(dst, src, directBytes, copied));
                        EMIT(ccu::EventWait(copied));
                    }
                    CCU_IF(relayBytes != 0) {
                        src.addr = cfg.source[p];
                        src.addr += directBytes;
                        dst.addr = cfg.output;
                        dst.addr += directBytes;
                        EMIT(ccu::LocalCopy(dst, src, relayBytes, copied));
                        EMIT(ccu::EventWait(copied));
                    }
                }
            }
        }
    }
    // Device observer must see the branch result/data completion before this epoch.
    done = epoch;
    return CcuResult::CCU_SUCCESS;
}

struct Options {
    int device = 0, die = 0, iterations = 24, timeoutMs = 10000;
    demo::Mode mode = demo::Copy;
    uint64_t maxPolls = 1000000;
    bool hold = false, checkOnly = false;
};
Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--check-runtime") { o.checkOnly = true; continue; }
        if (key == "--hold-gate") { o.hold = true; continue; }
        if (key == "--help") {
            std::puts("--device N --die 0|1 --mode gate|plan|copy --iterations N "
                      "--timeout-ms N --max-polls N --hold-gate --check-runtime");
            std::exit(0);
        }
        Require(i + 1 < argc, "missing option value");
        std::string v = argv[++i];
        if (key == "--device") o.device = std::stoi(v);
        else if (key == "--die") o.die = std::stoi(v);
        else if (key == "--iterations") o.iterations = std::stoi(v);
        else if (key == "--timeout-ms") o.timeoutMs = std::stoi(v);
        else if (key == "--max-polls") o.maxPolls = std::stoull(v);
        else if (key == "--mode") {
            Require(v == "gate" || v == "plan" || v == "copy", "invalid mode");
            o.mode = v == "gate" ? demo::Gate : v == "plan" ? demo::Plan : demo::Copy;
        } else throw std::runtime_error("unknown option: " + key);
    }
    Require(o.device >= 0 && o.die >= 0 && o.die <= 1 && o.iterations > 0 &&
            o.timeoutMs > 0 && o.maxPolls > 0, "invalid numeric option");
    return o;
}

void AbiCheck() {
    const char* symbols[] = {"HcommCcuEventAlloc", "HcommCcuEventGetAddr",
        "HcommCcuVariableAlloc", "HcommCcuVariableGetAddr", "HcommCcuInsCreate",
        "HcommCcuKernelRegisterStart", "HcommCcuKernelRegister",
        "HcommCcuKernelRegisterEnd", "HcommCcuKernelLaunch", "HcommThreadResGetInfo"};
    for (auto name : symbols) {
        void* ptr = dlsym(RTLD_DEFAULT, name);
        Require(ptr != nullptr, name);
        Dl_info info{};
        Require(dladdr(ptr, &info) != 0 && info.dli_fname, "dladdr failed");
        std::printf("ABI symbol=%s library=%s\n", name, info.dli_fname);
    }
    Require(HcommCcuKernelRegisterStart && HcommCcuKernelRegister &&
            HcommCcuKernelRegisterEnd && HcommCcuKernelLaunch, "weak CCU symbol missing");
    std::puts("ABI_CHECK PASS (no NPU execution)");
}

demo::Input MakeInput(unsigned iteration) {
    demo::Input in{};
    std::fill(std::begin(in.load), std::end(in.load), 1000);
    in.source = 1; in.destination = 2;
    in.bytes = iteration % 7 == 6 ? 0 : iteration % 2 ? 512 : demo::kCapacity;
    unsigned kind = iteration % 6;
    in.load[1 * 8 + 2] = kind == 0 ? 4 : kind == 4 ? 28 : kind == 5 ? 50 : 100;
    unsigned h = kind == 1 ? 0 : kind == 2 ? 3 : kind == 3 ? 7 : 4;
    in.load[1 * 8 + h] = 20;
    in.load[h * 8 + 2] = 20;
    if (kind == 3) { // equal-cost helpers: helper 4 must beat helper 7.
        in.load[1 * 8 + 4] = 20; in.load[4 * 8 + 2] = 20;
    }
    return in;
}
demo::Report Oracle(const demo::Input& in, uint64_t epoch) {
    // Enumerate candidates independently; direct first, then ascending helpers.
    std::vector<std::pair<uint64_t, unsigned>> candidates;
    uint64_t direct = in.load[in.source * 8 + in.destination];
    candidates.emplace_back(direct, 0);
    for (unsigned h = 0; h < 8; ++h) if (h != in.source && h != in.destination)
        candidates.emplace_back(8ULL + std::max(in.load[in.source * 8 + h],
                                               in.load[h * 8 + in.destination]), h + 1);
    const auto winner = *std::min_element(candidates.begin(), candidates.end());
    demo::Report r{};
    r.epoch = epoch; r.path = in.bytes ? winner.second : 0;
    r.directBytes = in.bytes;
    if (r.path) r.directBytes = in.bytes / (direct > 2 * winner.first ? 4 : 2) / 64 * 64;
    r.relayBytes = in.bytes - r.directBytes;
    return r;
}
uint32_t Pattern(unsigned iteration, unsigned path, unsigned index) {
    return 0x12300000U + iteration * 10007U + path * 8191U + index;
}
void Upload(void* dst, const void* src, size_t bytes) {
    CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
void Download(void* dst, const void* src, size_t bytes) {
    CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

void Run(const Options& o) {
    Phase("acl_init");
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(o.device));
    Phase("instance_create");
    HcommCcuResDescHandle desc = 0;
    CHECK(HcommCcuInsResDescCreate(o.die, &desc));
    const std::pair<HcommCcuResType, uint32_t> quotas[] = {
        {HCOMM_CCU_RES_TYPE_VARIABLE, 128}, {HCOMM_CCU_RES_TYPE_ADDRESS, 64},
        {HCOMM_CCU_RES_TYPE_EVENT, 32}, {HCOMM_CCU_RES_TYPE_CCU_THREAD, 4},
        {HCOMM_CCU_RES_TYPE_INSTRUCTION, 4096}};
    for (auto q : quotas) CHECK(HcommCcuInsResDescSetNum(desc, q.first, q.second));
    CcuInsHandle ins = 0;
    CHECK(HcommCcuInsCreate(&desc, 1, &ins));
    CHECK(HcommCcuInsResDescDestroy(desc));
    Config cfg{};
    cfg.mode = o.mode;
    demo::Mailbox box{};
    Phase("reserve_xn_cke");
    CHECK(HcommCcuVariableAlloc(ins, o.die, demo::XnCount, &cfg.vars));
    CHECK(HcommCcuEventAlloc(ins, o.die, 1, &cfg.gate));
    for (unsigned i = 0; i < demo::XnCount; ++i) {
        CHECK(HcommCcuVariableGetAddr(cfg.vars, i, &box.xn[i]));
        Require(box.xn[i] && !(box.xn[i] % 8), "bad mapped XN address");
    }
    CHECK(HcommCcuEventGetAddr(cfg.gate, 0, &box.gate));
    Require(box.gate && !(box.gate % 8), "bad mapped CKE address");
    Phase("thread_create");
    uint32_t notifyCount = 1;
    ThreadHandle thread = 0;
    CHECK(HcommThreadAlloc(COMM_ENGINE_CCU, 1, &notifyCount, &thread));
    aclrtStream ccuStream = nullptr, aivStream = nullptr;
    CHECK(HcommThreadResGetInfo(thread, THREAD_RES_TYPE_STREAM, sizeof(ccuStream), &ccuStream));
    Require(ccuStream != nullptr, "no CCU stream");
    CHECK(aclrtCreateStream(&aivStream));
    auto sync = [&](aclrtStream stream) { CHECK(aclrtSynchronizeStreamWithTimeout(stream, o.timeoutMs)); };

    void *inputDev = nullptr, *reportDev = nullptr, *sources = nullptr, *output = nullptr;
    CHECK(aclrtMalloc(&inputDev, sizeof(demo::Input), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&reportDev, sizeof(demo::Report), ACL_MEM_MALLOC_HUGE_FIRST));
    if (o.mode == demo::Copy) {
        Phase("payload_allocate_and_token");
        // A single allocation per token; never query across two unrelated allocations.
        aclrtMallocAttrValue module{}; module.moduleId = 3;
        aclrtMallocAttribute attr{ACL_RT_MEM_ATTR_MODULE_ID, module};
        aclrtMallocConfig allocCfg{&attr, 1};
        CHECK(aclrtMallocWithCfg(&sources, demo::kPaths * demo::kCapacity,
                                ACL_MEM_TYPE_HIGH_BAND_WIDTH, &allocCfg));
        CHECK(aclrtMallocWithCfg(&output, demo::kCapacity, ACL_MEM_TYPE_HIGH_BAND_WIDTH, &allocCfg));
        CHECK(HcommCcuGetMemToken(reinterpret_cast<uint64_t>(sources),
                                  demo::kPaths * demo::kCapacity, &cfg.sourceToken));
        CHECK(HcommCcuGetMemToken(reinterpret_cast<uint64_t>(output), demo::kCapacity, &cfg.outputToken));
        for (unsigned p = 0; p < demo::kPaths; ++p)
            cfg.source[p] = reinterpret_cast<uint64_t>(sources) + p * demo::kCapacity;
        cfg.output = reinterpret_cast<uint64_t>(output);
    }
    Phase("register");
    const void* args[] = {&cfg};
    CcuKernelHandle kernel = 0;
    CHECK(HcommCcuKernelRegisterStart(ins));
    CHECK(HcommCcuKernelRegister(ins, o.die, "AivPlannerCkeProbeV1",
        reinterpret_cast<const void*>(Worker), args, 1, &kernel));
    Phase("register_end");
    CHECK(HcommCcuKernelRegisterEnd(ins));
    uint32_t count = 0;
    CHECK(HcommCcuGetTaskArgsNum(kernel, &count));
    Require(count == 0, "unexpected taskArgs; the plan must come from AIV");
    Phase("aiv_xn_init");
    demo_init(aivStream, box);
    sync(aivStream);

    constexpr uint32_t sentinel = 0xfefefefe;
    std::vector<uint32_t> source(demo::kPaths * demo::kCapacity / 4);
    std::vector<uint32_t> out(demo::kCapacity / 4);
    for (int it = 0; it < o.iterations; ++it) {
        auto input = MakeInput(it);
        const uint64_t epoch = static_cast<uint64_t>(it) + 1;
        const auto expected = Oracle(input, epoch);
        Upload(inputDev, &input, sizeof(input));
        demo::Report report{};
        Upload(reportDev, &report, sizeof(report));
        if (o.mode == demo::Copy) {
            for (unsigned p = 0; p < demo::kPaths; ++p)
                for (unsigned j = 0; j < demo::kCapacity / 4; ++j)
                    source[p * demo::kCapacity / 4 + j] = Pattern(it, p, j);
            Upload(sources, source.data(), source.size() * 4);
            std::fill(out.begin(), out.end(), sentinel);
            Upload(output, out.data(), out.size() * 4);
        }
        std::printf("ITER_BEGIN mode=%u iteration=%d epoch=%lu\n", unsigned(o.mode), it, epoch);
        // Submit the same task before the AIV has computed any plan. The host
        // supplies neither helper nor split via launch arguments.
        CHECK(HcommCcuKernelLaunch(thread, kernel, nullptr, 0));
        if (o.hold && it == 0) {
            Phase("negative_control_gate_held");
            demo_plan(aivStream, inputDev, reportDev, box, epoch, 0);
            sync(aivStream);
            bool ready = false;
            for (int retry = 0; retry < 20; ++retry) {
                demo_observe(aivStream, reportDev, box, epoch, 0, 1);
                sync(aivStream);
                Download(&report, reportDev, sizeof(report));
                Require(report.done == 0, "CCU completed before AIV trigger");
                ready = report.ready == 1;
                if (ready) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            Require(ready, "negative control inconclusive: CCU never reached pre-gate ready");
            if (o.mode == demo::Copy) {
                Download(out.data(), output, out.size() * 4);
                Require(std::all_of(out.begin(), out.end(), [](uint32_t x) { return x == sentinel; }),
                        "payload changed before trigger");
            }
            std::puts("GATE_HELD PASS (CCU ready, no completion/data before AIV trigger)");
            demo_fire(aivStream, box);
        } else {
            demo_plan(aivStream, inputDev, reportDev, box, epoch, 1);
        }
        // This AIV observer is queued immediately, before any host completion
        // synchronization. It waits on the CCU-written epoch with a finite bound.
        demo_observe(aivStream, reportDev, box, epoch, 1, o.maxPolls);
        sync(aivStream);
        Download(&report, reportDev, sizeof(report));
        Require(!report.timedOut && report.done == epoch, "AIV did not observe CCU completion epoch");
        sync(ccuStream);
        Require(report.path == expected.path && report.directBytes == expected.directBytes &&
                report.relayBytes == expected.relayBytes && report.epoch == epoch,
                "AIV plan differs from CPU validation oracle");
        Require(report.seenPath == (o.mode == demo::Gate ? 1 : expected.path), "CCU took wrong branch");
        if (o.mode == demo::Copy) {
            Download(out.data(), output, out.size() * 4);
            for (unsigned j = 0; j < out.size(); ++j) {
                uint32_t want = j * 4 >= input.bytes ? sentinel :
                    Pattern(it, j * 4 < expected.directBytes ? 0 : expected.path, j);
                if (out[j] != want) throw std::runtime_error("payload mismatch word=" + std::to_string(j));
            }
        }
        std::printf("ITER_PASS mode=%u iteration=%d epoch=%lu path=%lu direct=%lu relay=%lu\n",
            unsigned(o.mode), it, epoch, report.path, report.directBytes, report.relayBytes);
    }
    Phase("cleanup");
    CHECK(HcommThreadFree(&thread, 1));
    CHECK(HcommCcuInsDestroy(ins));
    CHECK(aclrtDestroyStream(aivStream));
    if (output) CHECK(aclrtFree(output));
    if (sources) CHECK(aclrtFree(sources));
    CHECK(aclrtFree(reportDev)); CHECK(aclrtFree(inputDev));
    CHECK(aclrtResetDevice(o.device)); CHECK(aclFinalize());
    std::printf("RESULT PASS mode=%u iterations=%d device=%d die=%d\n",
                unsigned(o.mode), o.iterations, o.device, o.die);
}
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const auto options = Parse(argc, argv);
        AbiCheck();
        if (!options.checkOnly) Run(options);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "RESULT FAIL reason=%s\n", e.what());
        // Do not block in cleanup of a failed/waiting CCU task. This executable
        // is process-isolated; the launcher also applies a hard timeout.
        std::fflush(nullptr);
        std::_Exit(1);
    }
}
