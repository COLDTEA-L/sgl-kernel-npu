#ifndef HEP_VECTOR_PAYLOAD
#define HEP_VECTOR_PAYLOAD 1
#endif
#include "api.h"
#include "device.h"
#include "channel_protocol.h"
#include "self_copy_plan.h"
#include "fast_plan_topology.h"
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_ccu_res.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_res.h>
#include <hcomm/ccu/ccu_launch.h>
#include <hcomm/ccu/ccu_res.h>
#include <hcomm/ccu/ccu_primitives.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <arpa/inet.h>

namespace ccu = AscendC::ccu;
namespace {
thread_local std::string lastError;
// Build-time diagnostics only: no extra CCU instructions or device polling.
thread_local const char* buildStage="not_entered";
thread_local uint32_t buildPhase=UINT32_MAX;
thread_local uint32_t buildRank=UINT32_MAX;
thread_local const char* buildProfile="unknown";
bool TraceBuild() {
    const char* value=std::getenv("HEP_DEBUG_CCU_BUILD");
    return value && std::strcmp(value,"1")==0;
}
void BuildStage(const char* stage) {
    buildStage=stage;
    if(TraceBuild()) {
        std::fprintf(stderr,"HEP_CCU_BUILD_STAGE rank=%u profile=%s phase=%u stage=%s\n",buildRank,buildProfile,buildPhase,stage);
        std::fflush(stderr);
    }
}
void EmitFailure(CcuResult result,const char* operation) {
    std::fprintf(stderr,"HEP_CCU_EMIT_FAIL phase=%u stage=%s rc=%d operation=%s\n",
        buildPhase,buildStage,int(result),operation);
    std::fflush(stderr);
}
void Check(long code, const char* where) {
    if (code) throw std::runtime_error(std::string(where) + " rc=" + std::to_string(code));
}
void Require(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
#define CHECK(x) Check(static_cast<long>(x), #x)
#define EMIT(x) do { auto result = (x); if (result != CcuResult::CCU_SUCCESS) { EmitFailure(result,#x); return result; } } while (0)
#define API_BEGIN try {
#define API_END } catch (const std::exception& e) { lastError=e.what(); return -1; } return 0;

#include "ccu_self_copy.h"

struct Peer { std::vector<ChannelHandle> channels; };
struct KernelConfig {
    CcuVariableHandle variables;
    CcuEventHandle gate;
    CcuVariableHandle traceVariables;
    bool cachedCombine;
    uint64_t token, arena;
    hep::Config config;
    hep::Layout layout;
    const std::vector<Peer>* peers;
    const std::vector<uint64_t>* arenasAndTokens;
    uint32_t stages=2;
    bool knownCounts=false;
};
// Two static transport profiles share this builder. Each invocation launches
// only one profile. They fix metadata/gate sequencing at registration; runtime
// routing, byte counts and helper choices still come from the AIV via XN.
// All independent writes are issued before waiting on any peer's completion.
CcuResult TransferBatchBody(CcuKernelArg opaque) {
    BuildStage("shared_variables");
    const auto& k=*static_cast<const KernelConfig*>(opaque);
    const auto c=k.config;
    ccu::Event gate(k.gate);
    ccu::Variable epoch(k.variables,hep::Epoch),done(k.variables,hep::Done);
    ccu::Variable errorStatus(k.variables,hep::ErrorStatus);
    std::unique_ptr<ccu::Variable> traceProgress,traceEpoch;
    if(k.traceVariables) {
        traceProgress=std::make_unique<ccu::Variable>(k.traceVariables,0);
        traceEpoch=std::make_unique<ccu::Variable>(k.traceVariables,1);
    }
    // Host builder emits debug instructions only when explicitly enabled.
    auto mark=[&](uint32_t phase,uint32_t step,uint32_t peer=UINT32_MAX) {
        if(traceProgress) *traceProgress=(uint64_t(phase)<<56)|(uint64_t(step)<<48)|peer;
    };
    auto sawEpoch=[&] {if(traceEpoch) *traceEpoch=epoch;};
    mark(0,1);
    ccu::Variable failed,token,metaBytes;
    token=k.token; metaBytes=hep::CountPitch(c)*8ULL;
    ccu::LocalAddr metadataSource;
    metadataSource.addr=k.arena+k.layout.counts; metadataSource.token=token;
    struct Slot {
        ccu::Variable source,receive,direct,relay,path;
        ccu::Variable remoteAddress,remoteError;
        ccu::LocalAddr src,altSrc;
        ccu::RemoteAddr dst,altDst;
        ccu::Event directDone,relayDone;
        Slot(CcuVariableHandle variables,uint32_t peer,ChannelHandle channel)
          : source(variables,hep::PeerSlot(peer,hep::SourceAddress)),
            receive(variables,hep::PeerSlot(peer,hep::ReceiveAddress)),
            direct(variables,hep::PeerSlot(peer,hep::DirectBytes)),
            relay(variables,hep::PeerSlot(peer,hep::RelayBytes)),
            path(variables,hep::PeerSlot(peer,hep::PathIndex)),
            remoteAddress(ccu::GetResByChannel<ccu::Variable>(channel,0)),
            remoteError(ccu::GetResByChannel<ccu::Variable>(channel,1)) {}
    };
    std::vector<std::unique_ptr<Slot>> slots(c.world);
    BuildStage("peer_slots");
    for(uint32_t p=0;p<c.world;++p) if(p!=c.rank)
        slots[p]=std::make_unique<Slot>(k.variables,p,k.peers->at(p).channels.at(0));
    BuildStage("self_copy_resources");
    CcuSelfCopy selfCopy;
    BuildStage("self_copy_command_variables");
    ccu::Variable selfSource(k.variables,hep::PeerSlot(c.rank,hep::SourceAddress));
    ccu::Variable selfReceive(k.variables,hep::PeerSlot(c.rank,hep::ReceiveAddress));
    ccu::Variable selfChunks(k.variables,hep::SelfChunks);
    std::array<ccu::Variable,4> selfGo={ccu::Variable(k.variables,hep::SelfGo0),
        ccu::Variable(k.variables,hep::SelfGo1),ccu::Variable(k.variables,hep::SelfGo2),ccu::Variable(k.variables,hep::SelfGo3)};
    ccu::LocalAddr selfSrc,selfDst;
    // send/recv are consecutive rounded arena allocations. Raw matrix strides
    // are checked against allocatedStride; valid own-row bytes never exceed
    // this bound, even when a later matrix_prepare changes recordBytes.
    const uint64_t maxSelfChunks=(k.layout.recv-k.layout.send)/hep::SelfChunkBytes;
    for(uint32_t phase=0;phase<k.stages;++phase) {
        buildPhase=phase;
        BuildStage("metadata_and_gates");
        const uint32_t readyNotify=hep::channel::Ready,metaNotify=hep::channel::Metadata,
            addressNotify=hep::channel::AddressAndError,payloadNotify=hep::channel::Payload;
        mark(phase,2);
        EMIT(ccu::EventWait(gate));
        sawEpoch();mark(phase,3);
        // Host-side builder condition: no runtime branch may skip a rendezvous.
        const auto command=k.knownCounts?hep::PayloadOnly:hep::TransportCommand(k.cachedCombine,phase);
        if(command != hep::PayloadOnly) {
            for(uint32_t p=0;p<c.world;++p) if(p!=c.rank)
                EMIT(ccu::NotifyRecord(k.peers->at(p).channels[0],readyNotify));
            for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
                mark(phase,4,p);
                EMIT(ccu::NotifyWait(k.peers->at(p).channels[0],readyNotify));
            }
            const bool full=command==hep::FullCounts;
            const uint64_t rowBytes=full?hep::CountPitch(c)*8ULL:64;
            metadataSource.addr=k.arena+(full?k.layout.counts:k.layout.control);
            metaBytes=rowBytes;
            for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
                auto& v=*slots[p];
                v.dst.addr=k.arenasAndTokens->at(2*p)+(full?k.layout.matrix:k.layout.controlMatrix)+uint64_t(c.rank)*rowBytes;
                v.dst.token=k.arenasAndTokens->at(2*p+1);
                mark(phase,5,p);
                EMIT(ccu::Write(k.peers->at(p).channels[0],v.dst,metadataSource,metaBytes,v.directDone));
            }
            for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
                mark(phase,6,p);
                EMIT(ccu::EventWait(slots[p]->directDone));
                EMIT(ccu::NotifyRecord(k.peers->at(p).channels[0],metaNotify));
            }
            for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
                mark(phase,7,p);
                EMIT(ccu::NotifyWait(k.peers->at(p).channels[0],metaNotify));
            }
            mark(phase,8);done=epoch;
            mark(phase,9);EMIT(ccu::EventWait(gate));
            sawEpoch();mark(phase,10);
        }
        BuildStage("address_and_error");
        for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
            mark(phase,11,p);
            EMIT(ccu::WriteVariableWithNotify(k.peers->at(p).channels[0],slots[p]->receive,0,addressNotify,hep::channel::AddressMask));
            EMIT(ccu::WriteVariableWithNotify(k.peers->at(p).channels[0],errorStatus,1,addressNotify,hep::channel::ErrorMask));
        }
        // Error control piggybacks on the address handshake, including in the
        // cached Combine return (which has no standalone metadata round).
        // Visit ALL ranks including self in rank order: every rank chooses the
        // same last nonzero status without requiring unsupported compare ops.
        failed=0;
        for(uint32_t p=0;p<c.world;++p) {
            if(p==c.rank) { CCU_IF(errorStatus != 0) {failed=errorStatus;} }
            else {
                // One CKE, two distinct bits: addresses and errors may arrive
                // in either order. Wait for BOTH, including on cached return.
                mark(phase,12,p);
                EMIT(ccu::NotifyWait(k.peers->at(p).channels[0],addressNotify,hep::channel::AddressAndErrorMask));
                CCU_IF(slots[p]->remoteError != 0) {failed=slots[p]->remoteError;}
            }
        }
        BuildStage("remote_payload");
        for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
            auto& v=*slots[p]; const auto& channels=k.peers->at(p).channels;
            CCU_IF(failed != 0) {v.direct=0;v.relay=0;}
            v.src.addr=v.source; v.src.token=token;
            v.dst.addr=v.remoteAddress; v.dst.token=k.arenasAndTokens->at(2*p+1);
            v.altSrc.addr=v.source; v.altSrc.addr+=v.direct; v.altSrc.token=token;
            v.altDst.addr=v.remoteAddress; v.altDst.addr+=v.direct; v.altDst.token=v.dst.token;
            mark(phase,13,p);
            CCU_IF(v.direct != 0) { EMIT(ccu::Write(channels[0],v.dst,v.src,v.direct,v.directDone)); }
            for(uint64_t route=1;route<channels.size();++route) {
                CCU_IF(v.path == route) { CCU_IF(v.relay != 0) {
                    EMIT(ccu::Write(channels[route],v.altDst,v.altSrc,v.relay,v.relayDone));
                }}
            }
        }
        // Join local copy while the previously issued remote writes execute.
        // Failure is agreed across all peers before ANY payload/local copy.
        mark(phase,19);
        BuildStage("self_copy_emit");
        CCU_IF(failed == 0) {
            selfSrc.addr=selfSource;selfSrc.token=token;
            selfDst.addr=selfReceive;selfDst.token=token;
            EMIT(selfCopy.Emit(selfSrc,selfDst,selfChunks,selfGo,maxSelfChunks));
        }
        mark(phase,20);
        BuildStage("payload_completion");
        for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
            auto& v=*slots[p];
            mark(phase,14,p);
            CCU_IF(v.direct != 0) { EMIT(ccu::EventWait(v.directDone)); }
            CCU_IF(v.relay != 0) { EMIT(ccu::EventWait(v.relayDone)); }
            EMIT(ccu::NotifyRecord(k.peers->at(p).channels[0],payloadNotify));
        }
        for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
            mark(phase,15,p);
            EMIT(ccu::NotifyWait(k.peers->at(p).channels[0],payloadNotify));
        }
        mark(phase,16);errorStatus=failed;
        done=epoch;
    }
    BuildStage("body_complete");
    return CcuResult::CCU_SUCCESS;
}

// Public registration can flatten a C++ builder exception into INTERNAL.
// Preserve the original exception and the last construction checkpoint.
CcuResult TransferBatch(CcuKernelArg opaque) {
    const auto& k=*static_cast<const KernelConfig*>(opaque);
    buildStage="entry";buildPhase=UINT32_MAX;
    const char* profile=k.stages==1?"matrix":k.cachedCombine?"cached_combine":"full_counts";
    buildRank=k.config.rank;buildProfile=profile;
    try {
        const auto rc=TransferBatchBody(opaque);
        if(TraceBuild() || rc!=CcuResult::CCU_SUCCESS)
            std::fprintf(stderr,"HEP_CCU_BUILD_RESULT rank=%u profile=%s phase=%u stage=%s rc=%d\n",
                k.config.rank,profile,buildPhase,buildStage,int(rc));
        return rc;
    } catch(const ccu::detail::CcuException& e) {
        std::fprintf(stderr,"HEP_CCU_BUILD_EXCEPTION rank=%u profile=%s phase=%u stage=%s rc=%d what=%s\n",
            k.config.rank,profile,buildPhase,buildStage,int(e.code()),e.what());
        std::fflush(stderr);
        return e.code();
    } catch(const std::exception& e) {
        std::fprintf(stderr,"HEP_CCU_BUILD_EXCEPTION rank=%u profile=%s phase=%u stage=%s what=%s\n",
            k.config.rank,profile,buildPhase,buildStage,e.what());
        std::fflush(stderr);
        return CcuResult::CCU_E_INTERNAL;
    }
}

struct MailboxProbeConfig {
    CcuVariableHandle variables,traceVariables;
    CcuEventHandle gate;
    uint32_t rounds;
};
CcuResult MailboxProbe(CcuKernelArg opaque) {
    const auto& k=*static_cast<const MailboxProbeConfig*>(opaque);
    ccu::Event gate(k.gate);
    ccu::Variable source(k.variables,hep::SourceAddress),echo(k.variables,hep::ReceiveAddress);
    ccu::Variable epoch(k.variables,hep::Epoch),done(k.variables,hep::Done);
    ccu::Variable progress(k.traceVariables,0),seen(k.traceVariables,1);
    for(uint32_t round=1;round<=k.rounds;++round) {
        progress=(17ULL<<48)|round;
        EMIT(ccu::EventWait(gate));
        seen=epoch;
        progress=(18ULL<<48)|round;
        echo=source;
        done=epoch;
    }
    return CcuResult::CCU_SUCCESS;
}

struct Spec {
    uint32_t a, b, srcPhy, dstPhy, srcDie, dstDie, relayPhy;
    std::string kind, srcEid, dstEid;
};
std::vector<Spec> ReadManifest(const char* filename) {
    std::vector<Spec> result;
    if (!filename || !*filename) return result;
    std::ifstream file(filename);
    Require(bool(file), "cannot open peer manifest");
    auto fields = [](const std::string& line) {
        std::vector<std::string> values;
        std::stringstream stream(line); std::string value;
        while (std::getline(stream, value, '\t')) values.push_back(value);
        return values;
    };
    std::string line;
    Require(bool(std::getline(file, line)), "empty manifest");
    const auto names = fields(line);
    std::map<std::string, size_t> columns;
    for (size_t i = 0; i < names.size(); ++i) Require(columns.emplace(names[i], i).second, "duplicate manifest column");
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto row = fields(line);
        Require(row.size() == names.size(), "malformed manifest row");
        auto get = [&](const char* name) -> std::string { return row.at(columns.at(name)); };
        auto number = [&](const char* name) -> uint32_t {
            const std::string value = get(name); size_t consumed = 0;
            Require(!value.empty() && value[0] != '-', "invalid manifest integer");
            const auto parsed = std::stoull(value, &consumed);
            Require(consumed == value.size() && parsed <= UINT32_MAX, "invalid manifest integer");
            return static_cast<uint32_t>(parsed);
        };
        Spec spec{};
        spec.a=number("src_rank"); spec.b=number("dst_rank");
        spec.srcPhy=number("src_phy"); spec.dstPhy=number("dst_phy");
        spec.srcDie=number("src_die"); spec.dstDie=number("dst_die");
        spec.kind=get("kind"); spec.srcEid=get("src_eid"); spec.dstEid=get("dst_eid");
        spec.relayPhy=spec.kind == "relay" ? number("relay_phy") : UINT32_MAX;
        Require(spec.a < spec.b, "manifest pairs must be canonical");
        Require(spec.kind == "direct" || spec.kind == "relay" || spec.kind == "l1_graph",
                "supported manifest kinds are direct, relay, l1_graph");
        result.push_back(spec);
    }
    return result;
}
std::array<uint8_t,16> Eid(const std::string& text) {
    std::array<uint8_t,16> value{};
    if (inet_pton(AF_INET6, text.c_str(), value.data()) == 1) return value;
    std::string hex;
    for (char ch : text) if (ch != ':' && ch != '-') hex += ch;
    if (hex.size() == 34 && hex.substr(0,2) == "0x") hex.erase(0,2);
    Require(hex.size() == 32, "invalid 16-byte EID");
    for (size_t i=0; i<16; ++i) {
        size_t used=0; value[i]=static_cast<uint8_t>(std::stoul(hex.substr(2*i,2), &used, 16));
        Require(used == 2, "invalid EID hex");
    }
    return value;
}
struct Link { CommLink link; uint32_t layer; };
std::vector<Link> Links(HcclComm comm, uint32_t src, uint32_t dst) {
    uint32_t *layers=nullptr, count=0;
    CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
    std::vector<uint32_t> owned(layers, layers+count);
    std::vector<Link> result;
    for (auto layer:owned) {
        CommLink* links=nullptr; uint32_t size=0;
        CHECK(HcclRankGraphGetLinks(comm, layer, src, dst, &links, &size));
        for (uint32_t i=0;i<size;++i) if (links[i].linkAttr.linkProtocol == COMM_PROTOCOL_UBC_CTP)
            result.push_back(Link{links[i], layer});
    }
    std::sort(result.begin(),result.end(),[src,dst](const Link& a,const Link& b) {
        if(a.layer!=b.layer) return a.layer<b.layer;
        auto key=[src,dst](const Link& x) {
            std::array<uint8_t,32> k{};
            const auto* first=src<dst?x.link.srcEndpointDesc.commAddr.eid:x.link.dstEndpointDesc.commAddr.eid;
            const auto* second=src<dst?x.link.dstEndpointDesc.commAddr.eid:x.link.srcEndpointDesc.commAddr.eid;
            std::copy(first,first+16,k.begin());std::copy(second,second+16,k.begin()+16);
            return k;
        };
        return key(a)<key(b);
    });
    return result;
}
bool OnDie(HcclComm comm, uint32_t src, const Link& link, uint32_t die) {
    uint32_t actual=UINT32_MAX;
    auto rc=HcclRankGraphGetEndpointInfo(comm, src, &link.link.srcEndpointDesc,
        ENDPOINT_ATTR_DIE_ID, sizeof(actual), &actual);
    if(rc!=HCCL_SUCCESS) {
        std::fprintf(stderr,"HEP_LOCAL_DIE_QUERY_FAILED rank=%u expected_die=%u rc=%d\n",src,die,int(rc));
        Check(rc,"local endpoint DIE_ID query");
    }
    return actual == die;
}

struct Runtime {
    hep::Device device{};
    HcclComm comm=nullptr, metadata=nullptr;
    CcuInsHandle instance=0;
    CcuVariableHandle variables=0,traceVariables=0;
    CcuEventHandle gate=0;
    ThreadHandle thread=0;
    aclrtStream routeStream=nullptr, spareStream=nullptr, setupStream=nullptr, callerStream=nullptr;
    std::vector<Peer> peers;
    CcuKernelHandle fullCountsKernel=0,cachedCombineKernel=0,singleStageKernel=0,transportKernel=0;
    std::vector<uint64_t> xnAddresses;
    std::vector<uint32_t> plannerCapacities;
    uint64_t token=0, sequence=0;
    int32_t deviceId=-1;
    uint32_t localDie=0;
    bool dispatched=false,probeOnly=false,matrixMode=false,matrixPrepared=false,transportMode=false;
    std::mutex mutex;

    void* Pointer(uint64_t offset) const { return reinterpret_cast<void*>(device.arena+offset); }
    void Sync(aclrtStream stream) { CHECK(aclrtSynchronizeStreamWithTimeout(stream, 30000)); }
    template<typename T> std::vector<T> GatherHost(const std::vector<T>& local) {
        void *send=nullptr,*recv=nullptr;
        const size_t bytes=local.size()*sizeof(T);
        CHECK(aclrtMalloc(&send, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK(aclrtMalloc(&recv, bytes*device.config.world, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK(aclrtMemcpy(send,bytes,local.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK(HcclAllGather(send,recv,bytes,HCCL_DATA_TYPE_UINT8,metadata,setupStream));
        Sync(setupStream);
        std::vector<T> result(local.size()*device.config.world);
        CHECK(aclrtMemcpy(result.data(),bytes*device.config.world,recv,bytes*device.config.world,ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK(aclrtFree(send)); CHECK(aclrtFree(recv));
        return result;
    }
    void Upload(uint64_t offset,const void* data,size_t bytes) {
        CHECK(aclrtMemcpy(Pointer(offset),bytes,data,bytes,ACL_MEMCPY_HOST_TO_DEVICE));
    }
    void Allocate(const std::vector<uint32_t>& groups,const std::vector<uint32_t>& nodes) {
        const auto c=device.config;
        auto& l=device.layout;
        uint64_t total=0;
        auto take=[&](uint64_t bytes) {
            Require(bytes<=UINT64_MAX-511,"allocation alignment overflow");
            const auto rounded=(bytes+511)/512*512;
            Require(total<=UINT64_MAX-rounded,"arena size overflow");
            uint64_t start=total;total+=rounded;return start;
        };
        const auto wireMax=std::max(hep::Stride(c),hep::CombineStride(c));
        l.send=take(uint64_t(c.capacity)*wireMax);
        l.recv=take(uint64_t(c.capacity)*wireMax);
        l.accum=take(uint64_t(c.capacity)*hep::AccumStride(c));
        l.counts=take(hep::CountPitch(c)*8ULL);
        l.matrix=take(uint64_t(c.world)*hep::CountPitch(c)*8);
        l.offsets=take(c.world*2ULL*8);
        l.index=take(uint64_t(c.world)*c.tokens*4);
        l.mapping=take(uint64_t(c.capacity)*sizeof(hep::Mapping));
        l.state=take(sizeof(hep::State));
        l.choices=take(uint64_t(c.world)*c.world*sizeof(hep::Choice));
        l.loads=take(c.resources*8ULL);
        const uint64_t pathCount=uint64_t(c.world)*c.world*c.maxPaths;
        Require(pathCount<=UINT64_MAX/sizeof(hep::Path),"path table size overflow");
        l.paths=take(pathCount*sizeof(hep::Path));
        l.capacities=take(c.resources*4ULL);
        l.groups=take(c.world*4ULL);
        l.nodes=take(c.world*4ULL);
        l.xnMap=take(c.world*hep::PeerFields*8ULL);
        l.lastChoices=take(c.world*sizeof(hep::Choice));
        l.metrics=take(sizeof(hep::Metrics));
        l.countCache=take(2ULL*c.world*hep::CountPitch(c)*8);
        l.cacheEpoch=take(8);
        l.control=take(64);l.controlMatrix=take(c.world*64ULL);
        l.tasks=take(c.capacity*4ULL);l.heads=take(c.capacity*4ULL);
        l.tails=take(c.capacity*4ULL);l.next=take(c.capacity*4ULL);
        l.waitTrace=take(sizeof(hep::WaitTrace));
        l.fastTopology=take(sizeof(hep::FastTopology));
        l.planTiming=take(sizeof(hep::PlanTiming));
        l.stageTiming=take(sizeof(hep::StageTiming));
        l.indexed=take(hep::IndexedLayout(c).bytes);l.bytes=total;
        const char* profile=std::getenv("HEP_PROFILE_PLAN");
        device.profilePlan=profile && std::strcmp(profile,"1")==0;
        const char* stages=std::getenv("HEP_PROFILE_STAGES");
        device.profileStages=stages && std::strcmp(stages,"1")==0;
        void* allocation=nullptr;
        aclrtMallocAttrValue module{}; module.moduleId=3;
        aclrtMallocAttribute attr{ACL_RT_MEM_ATTR_MODULE_ID,module};
        aclrtMallocConfig config{&attr,1};
        CHECK(aclrtMallocWithCfg(&allocation,total,ACL_MEM_TYPE_HIGH_BAND_WIDTH,&config));
        device.arena=reinterpret_cast<uint64_t>(allocation);
        CHECK(aclrtMemset(allocation,total,0,total));
        CHECK(HcommCcuGetMemToken(device.arena,total,&token));
        Upload(l.groups,groups.data(),groups.size()*4);
        Upload(l.nodes,nodes.data(),nodes.size()*4);
        plannerCapacities.assign(c.resources,1000);
        Upload(l.capacities,plannerCapacities.data(),plannerCapacities.size()*4);
        std::printf("HEP_ARENA rank=%u bytes=%lu capacity=%u world=%u\n",c.rank,total,c.capacity,c.world);
        std::fflush(stdout);
    }
    void Catalog(const std::vector<uint32_t>& nodes,const std::vector<uint32_t>& dies,
                 bool l1,const std::vector<Spec>& specs) {
        const auto c=device.config;
        peers.resize(c.world);
        std::vector<hep::Path> local(uint64_t(c.world)*c.maxPaths);
        std::vector<std::array<uint8_t,32>> bindings(uint64_t(c.world)*c.maxPaths);
        std::vector<HcclChannelDesc> descriptions;
        std::vector<uint32_t> owners;
        for (uint32_t peer=0;peer<c.world;++peer) {
            if(peer==c.rank) continue;
            const auto links=Links(comm,c.rank,peer);
            // Endpoint attributes need not be resolvable for a remote descriptor in
            // this process (observed on CANN 9.3). Each peer validates its own
            // source endpoint. The reciprocal EID checks below bind our dst to
            // that validated peer src before any channel is acquired.
            const uint32_t baseLayer=nodes[c.rank]==nodes[peer]?0:1;
            auto base=std::find_if(links.begin(),links.end(),[&](const Link& link) {
                return link.layer==baseLayer && OnDie(comm,c.rank,link,dies[c.rank]);
            });
            if(base==links.end()) throw std::runtime_error("no supported UB_CTP base path: rank="+std::to_string(c.rank)+
                " peer="+std::to_string(peer)+" layer="+std::to_string(baseLayer)+
                " local_die="+std::to_string(dies[c.rank])+"; check per-rank dies (CLI --dies)");
            std::vector<std::pair<Link,hep::Path>> candidates;
            auto path=[&](bool network,uint32_t helper) {
                hep::Path p{1,network?2U:helper==UINT32_MAX?0U:1U,helper,0,0};
                if(network) {p.resource0=c.world*c.world+2*c.rank;p.resource1=c.world*c.world+2*peer+1;}
                else if(helper!=UINT32_MAX) {p.resource0=c.rank*c.world+helper;p.resource1=helper*c.world+peer;}
                else p.resource0=p.resource1=c.rank*c.world+peer;
                return p;
            };
            candidates.emplace_back(*base,path(baseLayer==1,UINT32_MAX));
            for(const auto& spec:specs) {
                Require(spec.a<c.world && spec.b<c.world,"manifest rank outside EP");
                if(!((spec.a==c.rank&&spec.b==peer)||(spec.b==c.rank&&spec.a==peer))) continue;
                const bool forward=spec.a==c.rank;
                Require(base->link.srcEndpointDesc.loc.device.devPhyId==(forward?spec.srcPhy:spec.dstPhy) &&
                        base->link.dstEndpointDesc.loc.device.devPhyId==(forward?spec.dstPhy:spec.srcPhy),
                        "manifest physical endpoint mismatch");
                Require(dies[c.rank]==(forward?spec.srcDie:spec.dstDie) &&
                        dies[peer]==(forward?spec.dstDie:spec.srcDie),"manifest IO die mismatch");
                if(spec.kind=="direct" && spec.srcEid=="-" && spec.dstEid=="-") continue;
                const auto a=Eid(forward?spec.srcEid:spec.dstEid);
                const auto b=Eid(forward?spec.dstEid:spec.srcEid);
                if(spec.kind=="direct") {
                    Require(std::equal(a.begin(),a.end(),base->link.srcEndpointDesc.commAddr.eid) &&
                            std::equal(b.begin(),b.end(),base->link.dstEndpointDesc.commAddr.eid),"direct EID binding mismatch");
                } else if(spec.kind=="l1_graph" && l1) {
                    auto found=std::find_if(links.begin(),links.end(),[&](const Link& link) {
                        return link.layer==1 && OnDie(comm,c.rank,link,dies[c.rank]) &&
                            std::equal(a.begin(),a.end(),link.link.srcEndpointDesc.commAddr.eid) &&
                            std::equal(b.begin(),b.end(),link.link.dstEndpointDesc.commAddr.eid);
                    });
                    Require(found!=links.end(),"manifest L1 endpoint missing from rank graph");
                    candidates.emplace_back(*found,path(true,UINT32_MAX));
                } else if(spec.kind=="relay") {
                    Require(baseLayer==0,"participant relay must stay in physical node");
                    uint32_t helper=UINT32_MAX;
                    for(uint32_t r=0;r<c.world;++r) if(r!=c.rank&&r!=peer&&nodes[r]==nodes[c.rank]) {
                        auto hl=Links(comm,c.rank,r);
                        if(!hl.empty()&&hl.front().link.dstEndpointDesc.loc.device.devPhyId==spec.relayPhy) {
                            Require(helper==UINT32_MAX,"ambiguous relay physical mapping");helper=r;
                        }
                    }
                    Require(helper!=UINT32_MAX,"relay is not a participant on this physical node");
                    Link relay=*base;
                    std::copy(a.begin(),a.end(),relay.link.srcEndpointDesc.commAddr.eid);
                    std::copy(b.begin(),b.end(),relay.link.dstEndpointDesc.commAddr.eid);
                    candidates.emplace_back(relay,path(false,helper));
                }
            }
            if(l1 && baseLayer==0 && std::none_of(candidates.begin(),candidates.end(),
                [](const auto& candidate){return candidate.second.kind==2;})) {
                auto found=std::find_if(links.begin(),links.end(),[&](const Link& link) {
                    return link.layer==1 && OnDie(comm,c.rank,link,dies[c.rank]);
                });
                if(found!=links.end()) candidates.emplace_back(*found,path(true,UINT32_MAX));
            }
            Require(candidates.size()<=c.maxPaths,"max_paths too small for manifest");
            for(size_t p=0;p<candidates.size();++p) {
                local[uint64_t(peer)*c.maxPaths+p]=candidates[p].second;
                auto& binding=bindings[uint64_t(peer)*c.maxPaths+p];
                const auto& endpoint=candidates[p].first.link;
                std::copy(endpoint.srcEndpointDesc.commAddr.eid,endpoint.srcEndpointDesc.commAddr.eid+16,binding.begin());
                std::copy(endpoint.dstEndpointDesc.commAddr.eid,endpoint.dstEndpointDesc.commAddr.eid+16,binding.begin()+16);
                HcclChannelDesc desc{};
                CHECK(HcclChannelDescInit(&desc,1));
                // CCU ignores external notify count configuration on some SDKs.
                // This is our usage hint; never assume it allocates a fifth CKE.
                desc.remoteRank=peer;desc.notifyNum=p==0?hep::channel::SlotsUsed:0;
                desc.channelProtocol=candidates[p].first.link.linkAttr.linkProtocol;
                desc.localEndpoint=candidates[p].first.link.srcEndpointDesc;
                desc.remoteEndpoint=candidates[p].first.link.dstEndpointDesc;
                descriptions.push_back(desc);owners.push_back(peer);
            }
        }
        auto global=GatherHost(local);
        auto endpointBindings=GatherHost(bindings);
        for(uint32_t a=0;a<c.world;++a) for(uint32_t b=a+1;b<c.world;++b)
            for(uint32_t p=0;p<c.maxPaths;++p) {
                const auto& f=global[(uint64_t(a)*c.world+b)*c.maxPaths+p];
                const auto& r=global[(uint64_t(b)*c.world+a)*c.maxPaths+p];
                Require(f.valid==r.valid&&f.kind==r.kind&&f.helper==r.helper,"nonreciprocal path catalog");
                const auto& fb=endpointBindings[(uint64_t(a)*c.world+b)*c.maxPaths+p];
                const auto& rb=endpointBindings[(uint64_t(b)*c.world+a)*c.maxPaths+p];
                Require(std::equal(fb.begin(),fb.begin()+16,rb.begin()+16)&&
                        std::equal(fb.begin()+16,fb.end(),rb.begin()),"nonreciprocal endpoint EIDs");
            }
        std::printf("HEP_CATALOG_VERIFIED rank=%u world=%u local_die=%u reciprocal_eids=1\n",
                    c.rank,c.world,dies[c.rank]);
        std::fflush(stdout);
        Upload(device.layout.paths,global.data(),global.size()*sizeof(hep::Path));
        auto compact=hep::BuildFastTopology(c,global.data(),nodes.data(),plannerCapacities.data());
        const char* reference=std::getenv("HEP_REFERENCE_PLANNER");
        if(reference && std::strcmp(reference,"1")==0) compact.enabled=0;
        const char* wide=std::getenv("HEP_COMPACT64_PLANNER");
        if(wide && std::strcmp(wide,"1")==0) compact.narrow=0;
        Upload(device.layout.fastTopology,&compact,sizeof(compact));
        // A rejected compact catalog is empty by design; it is not the node size.
        const auto localRanks=uint32_t(std::count(nodes.begin(),nodes.end(),nodes[c.rank]));
        std::printf("HEP_PLANNER_PROFILE rank=%u compact_l1=%u node_ranks=%u ub_bytes=%zu solver=%s reference_requested=%u profile_ticks=%u compact_cached_ranks=%u\n",
            c.rank,compact.enabled,localRanks,sizeof(hep::FastWork),
            !compact.enabled?"reference":compact.narrow?"register_waterfill32":"sorted_waterfill64",
            unsigned(reference && std::strcmp(reference,"1")==0),device.profilePlan,compact.count);
        std::vector<ChannelHandle> channels(descriptions.size());
        std::printf("HEP_CHANNEL_ACQUIRE rank=%u channels=%zu\n",c.rank,channels.size());
        std::fflush(stdout);
        CHECK(HcclChannelAcquire(comm,COMM_ENGINE_CCU,descriptions.data(),descriptions.size(),channels.data()));
        for(size_t i=0;i<channels.size();++i) peers[owners[i]].channels.push_back(channels[i]);
    }
    void Register(uint32_t die) {
        localDie=die;
        const auto c=device.config;
        const uint32_t variablesCount=hep::XnCount+c.world*hep::PeerFields;
        CHECK(HcommCcuVariableAlloc(instance,die,variablesCount,&variables));
        CHECK(HcommCcuEventAlloc(instance,die,1,&gate));
        std::fprintf(stderr,"HEP_SHARED_ALLOC_PASS rank=%u die=%u command_variables=%u global_slots=%u peer_fields=%u\n",
            c.rank,die,variablesCount,unsigned(hep::XnCount),unsigned(hep::PeerFields));
        for(uint32_t i=0;i<hep::XnCount;++i) CHECK(HcommCcuVariableGetAddr(variables,i,&device.xn[i]));
        CHECK(HcommCcuEventGetAddr(gate,0,&device.gate));
        xnAddresses.resize(c.world*hep::PeerFields);
        for(uint32_t i=0;i<xnAddresses.size();++i)
            CHECK(HcommCcuVariableGetAddr(variables,hep::XnCount+i,&xnAddresses[i]));
        Upload(device.layout.xnMap,xnAddresses.data(),xnAddresses.size()*8);
        // Tokens and registered fixed metadata slots are setup-only host data.
        // No CPU exchange or HCCL collective is used inside Dispatch/Combine.
        auto addresses=GatherHost(std::vector<uint64_t>{device.arena,token});
        if(device.debugWaitPolls) {
            CHECK(HcommCcuVariableAlloc(instance,die,2,&traceVariables));
            for(uint32_t i=0;i<2;++i) CHECK(HcommCcuVariableGetAddr(traceVariables,i,&device.traceXn[i]));
        }
        auto registerProfile=[&](const char* name,KernelConfig& config,CcuKernelHandle* handle) {
            const void* args[]={&config};
            const char* operation="RegisterStart";
            std::fprintf(stderr,"HEP_REGISTER_BEGIN rank=%u die=%u profile=%s stages=%u command_variables=%u self_chunk_bound=%lu self_chunk_control=unrolled_immediate\n",
                c.rank,die,name,config.stages,variablesCount,
                (config.layout.recv-config.layout.send)/hep::SelfChunkBytes);
            std::fflush(stderr);
            try {
                CHECK(HcommCcuKernelRegisterStart(instance));
                operation="KernelRegister";
                CHECK(HcommCcuKernelRegister(instance,die,name,
                    reinterpret_cast<const void*>(TransferBatch),args,1,handle));
                if(TraceBuild()) std::fprintf(stderr,"HEP_REGISTER_BUILT rank=%u profile=%s\n",c.rank,name);
                operation="RegisterEnd";
                CHECK(HcommCcuKernelRegisterEnd(instance));
                operation="GetTaskArgsNum";
                uint32_t count=0;CHECK(HcommCcuGetTaskArgsNum(*handle,&count));
                Require(count==0,"dynamic plan must come from XN");
            } catch(const std::exception& e) {
                std::fprintf(stderr,"HEP_REGISTER_FAIL rank=%u die=%u profile=%s operation=%s what=%s\n",
                    c.rank,die,name,operation,e.what());
                std::fflush(stderr);
                throw;
            }
            std::fprintf(stderr,"HEP_REGISTER_PROFILE_PASS rank=%u die=%u profile=%s\n",c.rank,die,name);
        };
        for(bool cached:{false,true}) {
            KernelConfig config{variables,gate,traceVariables,cached,token,device.arena,c,device.layout,&peers,&addresses};
            config.stages=hep::PayloadStages(device.singleGroup);
            auto* handle=cached?&cachedCombineKernel:&fullCountsKernel;
            // Separate register rounds retain the previously validated SDK limit.
            registerProfile(cached?"HierarchicalEpCachedCombine":"HierarchicalEpFullCounts",config,handle);
        }
        {
            // One logical matrix stage with TWO gates (counts, payload).
            // Separate registration; same production builder and diagnostics.
            KernelConfig config{variables,gate,traceVariables,false,token,device.arena,c,device.layout,&peers,&addresses};
            config.stages=1;
            registerProfile("HierarchicalEpSingleStage",config,&singleStageKernel);
        }
        for(uint32_t i=0;i<hep::XnCount;++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(variables,i,&address));
            Require(address==device.xn[i],"shared control XN mapping changed during registration");
        }
        uint64_t gateAddress=0;CHECK(HcommCcuEventGetAddr(gate,0,&gateAddress));
        Require(gateAddress==device.gate,"shared CKE mapping changed during registration");
        if(device.debugWaitPolls) for(uint32_t i=0;i<2;++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(traceVariables,i,&address));
            Require(address==device.traceXn[i],"debug XN mapping changed during registration");
        }
        for(uint32_t i=0;i<xnAddresses.size();++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(variables,hep::XnCount+i,&address));
            Require(address==xnAddresses[i],"XN mapping changed during registration");
        }
        std::printf("HEP_REGISTER_PASS rank=%u kernels=3 die=%u shared_mapping_stable=1 command_variables=%u notify_slots_used=%u address_error_mask=%u static_profiles=1 ordered_mmio=1 self_copy=ccu_grouped self_overlap=1\n",
            c.rank,die,variablesCount,hep::channel::SlotsUsed,unsigned(hep::channel::AddressAndErrorMask));
        std::printf("HEP_PAYLOAD_PROFILE rank=%u impl=%s tile_elements=4096 copy_tile_bytes=8192 double_buffer=%u planner_ub_offset=32768 phase_barriers=retained\n",c.rank,HEP_VECTOR_PAYLOAD?"vector":"scalar",unsigned(HEP_VECTOR_PAYLOAD));
        std::printf("HEP_METADATA_PROFILE rank=%u indexed=%u reverse_maps=dispatch_scoped parallel_prepare=%u expert_list_store=%s metadata_read=fields32\n",c.rank,device.indexedMetadata,device.indexedMetadata,device.indexedMetadata?"single_write":"cached_reference");
        std::printf("HEP_EXECUTION_PROFILE rank=%u mode=fused aiv_launches=1 ccu_launches=1 runtime_hccl_calls=0 planning_stages=1 configurable_aiv=1 count_reuse_available=1 node_global_target_planner=1\n",c.rank);
        std::printf("HEP_SCHEDULE_PROFILE rank=%u single_group=%u dispatch_stages=%u combine_stages=%u\n",
            c.rank,device.singleGroup,hep::PayloadStages(device.singleGroup),hep::PayloadStages(device.singleGroup));
        std::fflush(stdout);
    }
    void RegisterTransport() {
        Require(!sequence&&!transportKernel,"transport setup must precede execution");
        auto addresses=GatherHost(std::vector<uint64_t>{device.arena,token});
        KernelConfig config{variables,gate,traceVariables,false,token,device.arena,
            device.config,device.layout,&peers,&addresses};
        config.stages=1;config.knownCounts=true;
        const void* args[]={&config};
        CHECK(HcommCcuKernelRegisterStart(instance));
        CHECK(HcommCcuKernelRegister(instance,localDie,"NativeLayoutCcuTransport",
            reinterpret_cast<const void*>(TransferBatch),args,1,&transportKernel));
        CHECK(HcommCcuKernelRegisterEnd(instance));
        uint32_t count=0;CHECK(HcommCcuGetTaskArgsNum(transportKernel,&count));
        Require(count==0,"transport plan must come from AIV XN");
        for(uint32_t i=0;i<hep::XnCount;++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(variables,i,&address));
            Require(address==device.xn[i],"transport registration changed shared XN");
        }
        for(uint32_t i=0;i<xnAddresses.size();++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(variables,hep::XnCount+i,&address));
            Require(address==xnAddresses[i],"transport registration changed peer XN");
        }
        uint64_t address=0;CHECK(HcommCcuEventGetAddr(gate,0,&address));
        Require(address==device.gate,"transport registration changed gate");
        transportMode=true;
    }
    void Bind(void* stream) {
        int32_t current=-1;CHECK(aclrtGetDevice(&current));
        Require(current==deviceId,"runtime used on wrong device");
        Require(stream,"caller stream required");
        if(callerStream) Require(callerStream==stream,"runtime is bound to one caller stream");
        callerStream=stream;
    }
};

}

extern "C" const char* hep_last_error() {return lastError.c_str();}
extern "C" uint32_t hep_root_bytes() {return sizeof(HcclRootInfo);}
extern "C" int hep_get_root(void* root) {API_BEGIN CHECK(HcclGetRootInfo(static_cast<HcclRootInfo*>(root))); API_END}
extern "C" int hep_create_v2(uint32_t rank,uint32_t world,uint32_t tokens,uint32_t width,
    uint32_t topk,uint32_t capacity,const uint32_t* groups,const uint32_t* nodes,const uint32_t* dies,
    uint32_t maxPaths,uint32_t l1,const char* manifest,const void* root,const void* metadataRoot,uint32_t dispatchType,uint32_t combineType,void** handle) {
    API_BEGIN
    Require(hep_payload_implementation()==HEP_VECTOR_PAYLOAD,"host/device payload build mismatch; check LD_LIBRARY_PATH and use separate processes");
    Require(hep_device_protocol_version()==3,"host/device protocol mismatch; rebuild both shared libraries");
    Require(handle&&groups&&nodes&&dies&&root&&metadataRoot,"null create argument"); *handle=nullptr;
    Require(world>=2&&rank<world&&tokens>0&&width>0&&topk>0&&capacity>0&&maxPaths>0,"invalid dimensions");
    Require(uint64_t(world)*world+2ULL*world<=UINT32_MAX,"resource index overflow");
    Require(uint64_t(world)*tokens<=UINT32_MAX/topk,"record index overflow");
    Require(16ULL+uint64_t(topk)*12+uint64_t(width)*4 < (1ULL<<32),"record size overflow");
    Require(dispatchType<=hep::Fp8E4m3 && combineType<=hep::Bf16,"unsupported dispatch/combine dtype");
    auto runtime=std::make_unique<Runtime>(); auto& r=*runtime;
    r.device.config={rank,world,tokens,width,topk,capacity,maxPaths,world*world+2*world,dispatchType,combineType};
    r.device.localTokens=tokens;
    if(const char* value=std::getenv("HEP_DEBUG_WAIT_POLLS")) {
        const std::string text=value;size_t used=0;
        Require(!text.empty()&&text[0]!='-',"invalid HEP_DEBUG_WAIT_POLLS");
        r.device.debugWaitPolls=std::stoull(text,&used);
        Require(used==text.size()&&r.device.debugWaitPolls>0&&r.device.debugWaitPolls<=100000000,
                "HEP_DEBUG_WAIT_POLLS must be 1..100000000; unset for normal execution");
        std::printf("HEP_DEBUG_WAIT rank=%u polls=%llu diagnostics_only=1\n",rank,
            static_cast<unsigned long long>(r.device.debugWaitPolls));std::fflush(stdout);
    }
    CHECK(aclrtGetDevice(&r.deviceId));
    std::vector<uint32_t> group(groups,groups+world),node(nodes,nodes+world),die(dies,dies+world);
    for(uint32_t i=0;i<world;++i) Require(group[i]<world&&node[i]<world&&die[i]<=1,"invalid topology entry");
    for(uint32_t a=0;a<world;++a) for(uint32_t b=a+1;b<world;++b)
        Require(group[a]!=group[b]||node[a]==node[b],"a logical group cannot span physical nodes");
    CHECK(aclrtCreateStream(&r.setupStream));
    CHECK(HcclCommInitRootInfo(world,static_cast<const HcclRootInfo*>(root),rank,&r.comm));
    CHECK(HcclCommInitRootInfo(world,static_cast<const HcclRootInfo*>(metadataRoot),rank,&r.metadata));
    // A fixed-size handshake detects divergent shapes before variable-size setup collectives.
    uint64_t hash=1469598103934665603ULL;
    for(auto* v:{&group,&node,&die}) for(auto x:*v) {hash^=x;hash*=1099511628211ULL;}
    hash^=dispatchType;hash*=1099511628211ULL;hash^=combineType;hash*=1099511628211ULL;
    const char* referenceMeta=std::getenv("HEP_REFERENCE_METADATA");
    r.device.indexedMetadata=topk<=hep::MetaTopK&&!(referenceMeta&&std::strcmp(referenceMeta,"1")==0);
    const char* single=std::getenv("HEP_SINGLE_GROUP");
    const bool singleRequested=single&&std::strcmp(single,"1")==0;
    r.device.singleGroup=singleRequested&&hep::SingleGroupEligible(world,group.data(),node.data(),r.device.indexedMetadata);
    std::vector<uint64_t> signature{world,tokens,width,topk,capacity,maxPaths,l1,hash,r.device.debugWaitPolls,r.device.indexedMetadata,singleRequested,r.device.singleGroup};
    auto signatures=r.GatherHost(signature);
    for(uint32_t p=0;p<world;++p) Require(std::equal(signature.begin(),signature.end(),signatures.begin()+p*signature.size()),"rank configuration mismatch");
    CHECK(aclrtCreateStream(&r.routeStream));
    CHECK(HcclThreadAcquireWithStream(r.comm,COMM_ENGINE_CCU,r.routeStream,3,&r.thread));
    if(die[rank]==1) {
        r.spareStream=r.routeStream;
        CHECK(aclrtCreateStream(&r.routeStream));
        CHECK(HcclThreadAcquireWithStream(r.comm,COMM_ENGINE_CCU,r.routeStream,3,&r.thread));
    }
    uint32_t count=1;CHECK(HcclCommQueryCcuIns(r.comm,&r.instance,&count));
    Require(count==1&&r.instance,"expected communicator-owned CCU instance");
    r.Allocate(group,node);
    r.Catalog(node,die,l1!=0,ReadManifest(manifest));
    // Die IDs are device-local: peers may register on a different numbered die.
    r.Register(die[rank]);
    hep_init_launch(r.setupStream,r.device);
    r.Sync(r.setupStream);
    std::printf("HEP_CREATE_PASS rank=%u world=%u rounds=3 mode=fused\n",rank,world);
    std::fflush(stdout);
    *handle=runtime.release();
    API_END
}
extern "C" int hep_dispatch_v2(void* handle,void* stream,const void* hidden,const void* ranks,
    const void* experts,const void* weights,const void* background,void* output,void* ids,void* count,const void* scales,void* outputScales) {
    API_BEGIN
    Require(handle&&output&&ids&&count,"null dispatch output argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);r.Bind(stream);
    Require(!r.probeOnly,"mailbox probe consumes this handle; close it and create a fresh runtime");
    Require(!r.dispatched,"combine must consume the previous dispatch before reuse");
    Require(!r.matrixMode&&!r.transportMode,"raw handles cannot run MoE dispatch");
    Require(!r.device.localTokens||(hidden&&ranks&&experts&&weights),"null nonempty dispatch input");
    const bool mx=r.device.config.dispatchType==hep::Fp8E4m3;
    Require(mx?((scales||!r.device.localTokens)&&outputScales):(!scales&&!outputScales),"MX dispatch requires both input/output scales; unquantized dispatch requires neither");
    const hep::DispatchArgs args{reinterpret_cast<uint64_t>(hidden),reinterpret_cast<uint64_t>(ranks),
        reinterpret_cast<uint64_t>(experts),reinterpret_cast<uint64_t>(weights),reinterpret_cast<uint64_t>(background),
        reinterpret_cast<uint64_t>(output),reinterpret_cast<uint64_t>(ids),reinterpret_cast<uint64_t>(count),
        reinterpret_cast<uint64_t>(scales),reinterpret_cast<uint64_t>(outputScales)};
    const auto steps=hep::DispatchEpochs(r.device.singleGroup);
    Require(r.sequence<=UINT64_MAX-steps,"sequence exhausted; recreate runtime");
    CHECK(HcommCcuKernelLaunch(r.thread,r.fullCountsKernel,nullptr,0));
    hep_dispatch_fused_launch(stream,r.device,args,r.sequence);
    r.sequence+=steps;
    r.dispatched=true;
    API_END
}
extern "C" int hep_combine(void* handle,void* stream,const void* output,const void* background,
    uint32_t weighted,void* combined) {
    API_BEGIN
    Require(handle&&output,"null combine input argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);r.Bind(stream);
    Require(r.dispatched,"combine requires this runtime's current dispatch");
    Require(combined||!r.device.localTokens,"null nonempty combine output");
    const hep::CombineArgs args{reinterpret_cast<uint64_t>(output),reinterpret_cast<uint64_t>(background),
        reinterpret_cast<uint64_t>(combined),weighted};
    const uint64_t steps=hep::CombineEpochs(r.device.singleGroup,r.device.reuseCounts);
    Require(r.sequence<=UINT64_MAX-steps,"sequence exhausted; recreate runtime");
    CHECK(HcommCcuKernelLaunch(r.thread,r.device.reuseCounts?r.cachedCombineKernel:r.fullCountsKernel,nullptr,0));
    hep_combine_fused_launch(stream,r.device,args,r.sequence);
    r.sequence+=steps;
    r.dispatched=false;
    API_END
}
extern "C" int hep_synchronize(void* handle,uint64_t* status) {
    API_BEGIN
    Require(handle&&status,"null synchronize argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    if(r.callerStream) r.Sync(r.callerStream);
    if(r.device.debugWaitPolls) {
        CHECK(aclrtMemcpy(status,sizeof(hep::State),r.Pointer(r.device.layout.state),sizeof(hep::State),ACL_MEMCPY_DEVICE_TO_HOST));
        if(status[0]==hep::DeviceTimeout) {
            hep::WaitTrace t{};
            CHECK(aclrtMemcpy(&t,sizeof(t),r.Pointer(r.device.layout.waitTrace),sizeof(t),ACL_MEMCPY_DEVICE_TO_HOST));
            std::fprintf(stderr,"HEP_WAIT_TRACE rank=%u aiv_phase=%llu expected=%llu done=%llu command=%llu ccu_phase=%llu ccu_step=%llu peer=%u seen_epoch=%llu polls=%llu\n",
                r.device.config.rank,static_cast<unsigned long long>(t.phase),static_cast<unsigned long long>(t.expected),
                static_cast<unsigned long long>(t.done),static_cast<unsigned long long>(t.command),
                static_cast<unsigned long long>(t.progress>>56),static_cast<unsigned long long>((t.progress>>48)&255),
                uint32_t(t.progress),static_cast<unsigned long long>(t.seenEpoch),static_cast<unsigned long long>(t.polls));
            std::fflush(stderr);
            // CCU may still be blocked. Do not hide this snapshot behind its
            // stream synchronization. Terminate the diagnostic processes;
            // do not close/reuse this communicator after a bounded-poll timeout.
            throw std::runtime_error("diagnostic AIV wait expired; see HEP_WAIT_TRACE and terminate processes (not a measured hardware timeout)");
        }
    }
    r.Sync(r.routeStream);
    CHECK(aclrtMemcpy(status,sizeof(hep::State),r.Pointer(r.device.layout.state),sizeof(hep::State),ACL_MEMCPY_DEVICE_TO_HOST));
    Require(status[0]==0,"device reported routing/capacity/timeout error; inspect status[0]");
    API_END
}
extern "C" int hep_close(void* handle) {
    API_BEGIN
    if(!handle) return 0;
    auto* r=static_cast<Runtime*>(handle);
    if(r->callerStream) r->Sync(r->callerStream);
    r->Sync(r->routeStream);
    CHECK(HcclCommDestroy(r->comm)); CHECK(HcclCommDestroy(r->metadata));
    CHECK(aclrtDestroyStream(r->routeStream));
    if(r->spareStream) CHECK(aclrtDestroyStream(r->spareStream));
    CHECK(aclrtDestroyStream(r->setupStream));
    CHECK(aclrtFree(reinterpret_cast<void*>(r->device.arena)));
    delete r;
    API_END
}
extern "C" int hep_debug_plan(void* handle,uint64_t* output) {
    API_BEGIN
    Require(handle&&output,"null debug argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    const auto c=r.device.config;
    std::vector<hep::Choice> choices(c.world);
    std::vector<hep::Path> paths(uint64_t(c.world)*c.maxPaths);
    CHECK(aclrtMemcpy(choices.data(),choices.size()*sizeof(hep::Choice),
        r.Pointer(r.device.layout.lastChoices),
        choices.size()*sizeof(hep::Choice),ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(paths.data(),paths.size()*sizeof(hep::Path),
        r.Pointer(r.device.layout.paths+uint64_t(c.rank)*c.world*c.maxPaths*sizeof(hep::Path)),
        paths.size()*sizeof(hep::Path),ACL_MEMCPY_DEVICE_TO_HOST));
    for(uint32_t p=0;p<c.world;++p) {
        const auto choice=choices[p];
        const auto path=paths[uint64_t(p)*c.maxPaths+choice.path];
        const uint64_t row[]={p,choice.directBytes,choice.relayBytes,choice.path,path.kind,path.helper};
        std::copy(row,row+6,output+6*p);
    }
    API_END
}

// Legacy entry points retain their FP32 behavior and signatures.
extern "C" int hep_create(uint32_t rank,uint32_t world,uint32_t tokens,uint32_t width,
    uint32_t topk,uint32_t capacity,const uint32_t* groups,const uint32_t* nodes,const uint32_t* dies,
    uint32_t maxPaths,uint32_t l1,const char* manifest,const void* root,const void* metadataRoot,void** handle) {
    return hep_create_v2(rank,world,tokens,width,topk,capacity,groups,nodes,dies,maxPaths,l1,
        manifest,root,metadataRoot,hep::Fp32,hep::Fp32,handle);
}
extern "C" int hep_dispatch(void* handle,void* stream,const void* hidden,const void* ranks,
    const void* experts,const void* weights,const void* background,void* output,void* ids,void* count) {
    return hep_dispatch_v2(handle,stream,hidden,ranks,experts,weights,background,output,ids,count,nullptr,nullptr);
}
extern "C" int hep_record_bytes(void* handle,uint64_t* sizes) {
    API_BEGIN
    Require(handle&&sizes,"null record_bytes argument");
    const auto c=static_cast<Runtime*>(handle)->device.config;
    sizes[0]=hep::Stride(c);sizes[1]=hep::CombineStride(c);sizes[2]=hep::AccumStride(c);
    API_END
}

// Preparation is collective only through the caller's validation/setup, and
// excluded from timing. Only local row counts are uploaded; CCU gathers rows
// on EVERY run. payload is DEVICE memory, unlike the WIP host-copy assumption.
extern "C" int hep_matrix_prepare(void* handle,void* stream,const uint32_t* rowCounts,
    uint64_t recordBytes,const void* payload,uint64_t payloadBytes,const uint64_t* background) {
    API_BEGIN
    Require(handle&&stream&&rowCounts,"null matrix-prepare argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);r.Bind(stream);
    Require(!r.probeOnly&&!r.dispatched&&(r.sequence==0||r.matrixMode),"use a dedicated matrix handle");
    r.Sync(stream);r.Sync(r.routeStream);
    const auto c=r.device.config;
    Require(recordBytes>=64&&recordBytes%64==0,"matrix record bytes must be positive 64-byte multiples");
    const auto allocatedStride=std::max(hep::Stride(c),hep::CombineStride(c));
    Require(recordBytes<=allocatedStride,"record bytes exceed allocated wire stride");
    uint64_t total=0;for(uint32_t d=0;d<c.world;++d) total+=rowCounts[d];
    Require(total<=c.capacity,"matrix row sum exceeds send capacity");
    Require(payloadBytes==total*recordBytes&&(!payloadBytes||payload),"payload bytes must equal full row sum times stride");
    std::vector<uint64_t> counts(hep::CountPitch(c),0);
    for(uint32_t d=0;d<c.world;++d) counts[d]=rowCounts[d];
    if(background) {
        Require(background[0]<(1ULL<<63)&&background[1]<(1ULL<<63),"invalid background budget");
        counts[c.world+1]=background[0];counts[c.world+2]=background[1];
    }
    r.Upload(r.device.layout.counts,counts.data(),counts.size()*8);
    if(payloadBytes) CHECK(aclrtMemcpy(r.Pointer(r.device.layout.send),uint64_t(c.capacity)*allocatedStride,
        payload,payloadBytes,ACL_MEMCPY_DEVICE_TO_DEVICE));
    // Poison receive area when changing workloads; never clear inside timing.
    CHECK(aclrtMemset(r.Pointer(r.device.layout.recv),uint64_t(c.capacity)*allocatedStride,
        0xa5,uint64_t(c.capacity)*recordBytes));
    r.device.config.matrixRecordBytes=recordBytes;
    r.matrixMode=true;r.matrixPrepared=true;
    API_END
}
extern "C" int hep_matrix_run_mode(void* handle,void* stream,uint32_t mode) {
    API_BEGIN
    Require(handle&&stream&&mode<=2,"invalid matrix-run mode");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);r.Bind(stream);
    Require(r.matrixPrepared,"prepare a matrix workload before running");
    Require(r.sequence<=UINT64_MAX-2,"sequence exhausted; recreate runtime");
    auto d=r.device;d.directOnly=mode==1;d.forceDirectAfterPlan=mode==2;d.reuseCounts=0;
    CHECK(HcommCcuKernelLaunch(r.thread,r.singleStageKernel,nullptr,0));
    hep_matrix_launch(stream,d,r.sequence);
    r.sequence+=2;
    API_END
}
extern "C" int hep_matrix_run(void* handle,void* stream,uint32_t directOnly) {
    API_BEGIN
    Require(directOnly<=1,"invalid matrix-run direct flag");
    return hep_matrix_run_mode(handle,stream,directOnly);
    API_END
}
extern "C" int hep_matrix_read(void* handle,void* output,uint64_t outputBytes) {
    API_BEGIN
    Require(handle,"null matrix-read handle");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(r.matrixPrepared&&r.sequence,"run a prepared matrix before reading");
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    hep::State state{};
    CHECK(aclrtMemcpy(&state,sizeof(state),r.Pointer(r.device.layout.state),sizeof(state),ACL_MEMCPY_DEVICE_TO_HOST));
    Require(state.error==0,"matrix transfer reported a device error");
    const auto bytes=state.received*r.device.config.matrixRecordBytes;
    Require(outputBytes==bytes&&(!bytes||output),"output bytes must equal received records times stride");
    if(bytes) CHECK(aclrtMemcpy(output,outputBytes,r.Pointer(r.device.layout.recv),bytes,ACL_MEMCPY_DEVICE_TO_HOST));
    API_END
}
extern "C" int hep_set_direct_only(void* handle,uint32_t value) {
    API_BEGIN
    Require(handle&&value<=1,"invalid direct-only policy");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(r.sequence==0,"set policy before first Dispatch");
    r.device.directOnly=value;
    API_END
}
extern "C" int hep_execution_metrics(void* handle,uint64_t* output) {
    API_BEGIN
    Require(handle&&output,"null metrics argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    CHECK(aclrtMemcpy(output,12*8,r.Pointer(r.device.layout.metrics),
        12*8,ACL_MEMCPY_DEVICE_TO_HOST));
    API_END
}

extern "C" int hep_configure(void* handle,uint32_t dispatchCores,uint32_t combineCores,uint32_t reuseCounts) {
    API_BEGIN
    Require(handle,"null configure handle");
    auto valid=[](uint32_t v){return v==1||v==2||v==4||v==8||v==16;};
    Require(valid(dispatchCores)&&valid(combineCores)&&reuseCounts<=1,"AIV tiers must be 1/2/4/8/16; reuse_counts must be 0/1");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(r.sequence==0,"configure before first Dispatch");
    int64_t available=0;
    CHECK(aclrtGetDeviceInfo(uint32_t(r.deviceId),ACL_DEV_ATTR_VECTOR_CORE_NUM,&available));
    Require(available>=std::max(dispatchCores,combineCores),"AIV tier exceeds available resident vector cores");
    const std::vector<uint64_t> local{dispatchCores,combineCores,reuseCounts};
    auto all=r.GatherHost(local);
    for(uint32_t p=0;p<r.device.config.world;++p)
        Require(std::equal(local.begin(),local.end(),all.begin()+p*local.size()),"rank execution options mismatch");
    r.device.dispatchCores=dispatchCores;r.device.combineCores=combineCores;r.device.reuseCounts=reuseCounts;
    std::printf("HEP_OPTIONS rank=%u dispatch_aiv=%u combine_aiv=%u reuse_counts=%u available_aiv=%ld\n",
        r.device.config.rank,dispatchCores,combineCores,reuseCounts,available);
    std::printf("HEP_SCHEDULE_OPTIONS rank=%u single_group=%u dispatch_epochs=%u combine_epochs=%u pair_epochs=%u\n",
        r.device.config.rank,r.device.singleGroup,hep::DispatchEpochs(r.device.singleGroup),
        hep::CombineEpochs(r.device.singleGroup,reuseCounts),
        hep::DispatchEpochs(r.device.singleGroup)+hep::CombineEpochs(r.device.singleGroup,reuseCounts));
    std::fflush(stdout);
    API_END
}
extern "C" int hep_execution_metrics_v2(void* handle,uint64_t* output) {
    API_BEGIN
    Require(handle&&output,"null metrics argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    CHECK(aclrtMemcpy(output,17*8,r.Pointer(r.device.layout.metrics),
        17*8,ACL_MEMCPY_DEVICE_TO_HOST));
    API_END
}

extern "C" int hep_execution_schedule(void* handle,uint64_t* output) {
    API_BEGIN
    Require(handle&&output,"null schedule argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    const auto single=r.device.singleGroup;
    output[0]=single;output[1]=output[2]=hep::PayloadStages(single);
    output[3]=hep::DispatchEpochs(single);output[4]=hep::CombineEpochs(single,r.device.reuseCounts);
    API_END
}

extern "C" int hep_execution_metrics_v3(void* handle,uint64_t* output) {
    API_BEGIN
    Require(handle&&output,"null metrics argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    CHECK(aclrtMemcpy(output,sizeof(hep::Metrics),r.Pointer(r.device.layout.metrics),
        sizeof(hep::Metrics),ACL_MEMCPY_DEVICE_TO_HOST));
    API_END
}

extern "C" int hep_stage_timing(void* handle,uint64_t* output,uint64_t words) {
    API_BEGIN
    Require(handle&&output&&words==sizeof(hep::StageTiming)/8,"invalid stage-timing output size");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(r.device.profileStages,"stage timing requires HEP_PROFILE_STAGES=1 before create");
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    CHECK(aclrtMemcpy(output,sizeof(hep::StageTiming),r.Pointer(r.device.layout.stageTiming),
        sizeof(hep::StageTiming),ACL_MEMCPY_DEVICE_TO_HOST));
    API_END
}

extern "C" int hep_plan_timing(void* handle,uint64_t* output) {
    API_BEGIN
    Require(handle&&output,"null plan-timing argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(r.device.profilePlan,"plan timing requires HEP_PROFILE_PLAN=1 before create");
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    CHECK(aclrtMemcpy(output,sizeof(hep::PlanTiming),r.Pointer(r.device.layout.planTiming),
        sizeof(hep::PlanTiming),ACL_MEMCPY_DEVICE_TO_HOST));
    API_END
}

extern "C" int hep_mailbox_probe(void* handle,void* stream,uint32_t rounds,uint64_t* status) {
    API_BEGIN
    Require(handle&&stream&&status&&rounds>0&&rounds<=64,"invalid mailbox probe argument");
    auto& r=*static_cast<Runtime*>(handle);
    {
        std::lock_guard<std::mutex> lock(r.mutex);r.Bind(stream);
        Require(r.device.debugWaitPolls>0,"mailbox probe requires HEP_DEBUG_WAIT_POLLS");
        Require(!r.probeOnly&&!r.dispatched&&r.sequence==0,"mailbox probe requires a fresh handle");
        r.probeOnly=true;
        MailboxProbeConfig config{r.variables,r.traceVariables,r.gate,rounds};
        const void* args[]={&config};CcuKernelHandle kernel=0;
        CHECK(HcommCcuKernelRegisterStart(r.instance));
        CHECK(HcommCcuKernelRegister(r.instance,r.localDie,"HierarchicalEpMailboxProbe",
            reinterpret_cast<const void*>(MailboxProbe),args,1,&kernel));
        CHECK(HcommCcuKernelRegisterEnd(r.instance));
        for(uint32_t i=0;i<hep::XnCount;++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(r.variables,i,&address));
            Require(address==r.device.xn[i],"probe changed control XN mapping");
        }
        uint64_t gateAddress=0;CHECK(HcommCcuEventGetAddr(r.gate,0,&gateAddress));
        Require(gateAddress==r.device.gate,"probe changed gate mapping");
        for(uint32_t i=0;i<2;++i) {
            uint64_t address=0;CHECK(HcommCcuVariableGetAddr(r.traceVariables,i,&address));
            Require(address==r.device.traceXn[i],"probe changed debug XN mapping");
        }
        CHECK(HcommCcuKernelLaunch(r.thread,kernel,nullptr,0));
        hep_mailbox_probe_launch(stream,r.device,rounds);
    }
    // The regular diagnostic synchronization prints HEP_WAIT_TRACE before
    // waiting on a possibly blocked CCU, and fills the same status ABI.
    if(hep_synchronize(handle,status)) return -1;
    Require(status[3]==rounds&&status[7]==rounds,"incomplete mailbox probe");
    API_END
}

extern "C" int hep_set_local_tokens(void* handle,uint32_t tokens) {
    API_BEGIN
    Require(handle,"null local tokens handle");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(!r.sequence&&!r.dispatched&&!r.matrixMode&&!r.probeOnly,"set local tokens before first MoE dispatch");
    Require(tokens<=r.device.config.tokens,"local tokens exceed common allocation bound");
    r.device.localTokens=tokens;
    std::printf("HEP_LOCAL_TOKENS rank=%u actual=%u bound=%u\n",r.device.config.rank,tokens,r.device.config.tokens);
    std::fflush(stdout);
    API_END
}

// Rebind per-call local shape and policy only at a completed MoE pair boundary.
// The registered CCU graph, addresses, common token bound and sequence survive.
extern "C" int hep_prepare_iteration(void* handle,uint32_t tokens,uint32_t directOnly) {
    API_BEGIN
    Require(handle&&directOnly<=1,"invalid iteration arguments");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(!r.dispatched&&!r.matrixMode&&!r.probeOnly&&!r.transportMode,"prepare iteration requires a completed MoE pair");
    Require(tokens<=r.device.config.tokens,"local tokens exceed registered bound");
    if(r.callerStream) r.Sync(r.callerStream);
    r.Sync(r.routeStream);
    if(r.sequence) {
        hep::State state{};
        CHECK(aclrtMemcpy(&state,sizeof(state),r.Pointer(r.device.layout.state),sizeof(state),ACL_MEMCPY_DEVICE_TO_HOST));
        Require(!state.error,"cannot reuse failed MoE runtime");
    }
    r.device.localTokens=tokens;r.device.directOnly=directOnly;
    // DispatchKernel clears its state and count-cache epoch before rebuilding
    // both count matrices. Do not reset XN/CKE or reuse a previous call's plan.
    API_END
}

// Collective setup only. Raw transport and hierarchical MoE use separate handles.
extern "C" int hep_transport_configure(void* handle) {
    API_BEGIN
    Require(handle,"null transport handle");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);
    Require(!r.probeOnly&&!r.matrixMode&&!r.dispatched&&!r.transportMode&&!r.sequence,"transport requires a fresh handle");
    r.RegisterTransport();
    API_END
}
extern "C" int hep_transport_abi() {return 1;}
extern "C" int hep_transport(void* handle,void* stream,const void* input,void* output,
    const void* matrix,uint64_t sendRows,uint64_t recvRows,uint64_t rowBytes,
    uint32_t transpose,uint32_t directOnly) {
    API_BEGIN
    Require(handle&&stream&&matrix,"null transport argument");
    auto& r=*static_cast<Runtime*>(handle);std::lock_guard<std::mutex> lock(r.mutex);r.Bind(stream);
    Require(r.transportMode&&r.transportKernel,"configure raw transport before use");
    const auto c=r.device.config;
    const auto stride=std::max(hep::Stride(c),hep::CombineStride(c));
    Require(rowBytes&&rowBytes%32==0&&rowBytes<=stride,"raw row bytes must be 32-byte aligned and fit arena");
    Require(sendRows<=c.capacity&&recvRows<=c.capacity,"native transport capacity exceeded");
    Require((!sendRows||input)&&(!recvRows||output),"null nonempty native buffer");
    Require(transpose<=1&&directOnly<=1,"invalid transport flags");
    Require(r.sequence<UINT64_MAX,"sequence exhausted");
    auto d=r.device;d.transportMatrix=reinterpret_cast<uint64_t>(matrix);
    d.transportTranspose=transpose;d.config.matrixRecordBytes=rowBytes;
    d.directOnly=directOnly;d.reuseCounts=0;
    // Native PyTorch buffers need not be CCU-registered. Local asynchronous
    // staging is included in operator timings, never hidden as preparation.
    if(sendRows) CHECK(aclrtMemcpyAsync(r.Pointer(d.layout.send),sendRows*rowBytes,
        input,sendRows*rowBytes,ACL_MEMCPY_DEVICE_TO_DEVICE,stream));
    CHECK(HcommCcuKernelLaunch(r.thread,r.transportKernel,nullptr,0));
    hep_transport_launch(stream,d,r.sequence,sendRows,recvRows);
    ++r.sequence;
    if(recvRows) CHECK(aclrtMemcpyAsync(output,recvRows*rowBytes,r.Pointer(d.layout.recv),
        recvRows*rowBytes,ACL_MEMCPY_DEVICE_TO_DEVICE,stream));
    API_END
}
