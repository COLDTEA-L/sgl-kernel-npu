#pragma once
#include <cstdint>

// The same bounded routing program is compiled for CPU validation and AIV.
// HEP_GM preserves device address spaces in the device translation unit.
#ifndef HEP_FN
#define HEP_FN inline
#define HEP_GM
#endif
namespace hep {
enum Error : uint64_t { Ok, BadRoute, Capacity, BadRecord, DeviceTimeout };
enum Stage : uint32_t { DispatchPrimary, DispatchExpand, CombinePrimary, CombineReturn };
enum Field : uint32_t { SourceAddress, ReceiveAddress, DirectBytes, RelayBytes, PathIndex,
    Epoch, Done, CommandMode, ErrorStatus, SelfChunks, SelfGo0, SelfGo1, SelfGo2, SelfGo3, XnCount };
// Five independent command variables per peer; epoch/done are per operator phase.
constexpr uint32_t PeerFields = 5;
HEP_FN uint32_t PeerSlot(uint32_t peer, uint32_t field) { return XnCount + peer * PeerFields + field; }
HEP_FN bool NeedsMultipath(uint64_t stage) {
    return stage == DispatchExpand || stage == CombinePrimary;
}
struct PlanStats { uint64_t before, after, accepted, moves, halfPeak, policy; };
struct Metrics {
    uint64_t planCalls, metadataRounds, payloadRounds, planPhase;
    uint64_t relayBytes[4], relayFlows[4];
    uint64_t countRounds, controlRounds, cachedPhases, metadataSentBytes, aivBlocks;
    PlanStats plan{};
};
enum Command : uint64_t { FullCounts, ControlOnly, PayloadOnly };
// Transport sequencing is operator-static, never a routing/planner decision.
// Both the AIV producer and registered CCU program use this phase contract.
HEP_FN uint64_t TransportCommand(bool cachedCombine,uint32_t phase) {
    return !cachedCombine?FullCounts:phase==0?ControlOnly:PayloadOnly;
}
enum DType : uint32_t { Fp32 = 0, Bf16 = 1, Fp8E4m3 = 2 };
struct Config {
    uint32_t rank, world, tokens, width, topk, capacity, maxPaths, resources;
    uint32_t dispatchType = Fp32, combineType = Fp32;
    uint64_t matrixRecordBytes = 0; // raw matrix/native transport stride; hierarchical MoE stays zero
};
struct Header { uint32_t source, token, primary, reserved; };
struct Route { int32_t rank, expert; float weight; };
struct Mapping { uint32_t source, token, slot, primary; int32_t expert; float weight; };
struct Path { uint32_t valid, kind, helper, resource0, resource1; };
struct Choice { uint64_t directBytes, relayBytes, path; };
// Diagnostics can execute the full planner and discard only its routing
// choice at publication. Preserve total bytes and the original candidate.
HEP_FN Choice PayloadChoice(Choice candidate,bool forceDirect) {
    return forceDirect?Choice{candidate.directBytes+candidate.relayBytes,0,0}:candidate;
}
struct State {
    uint64_t error, received, experts, packed, phase, relayBytes, relayFlows, sequence;
};
template<typename T> HEP_FN T Read(HEP_GM const T* source) {
    T value{};
    auto* dst = reinterpret_cast<uint8_t*>(&value);
    auto* src = reinterpret_cast<HEP_GM const uint8_t*>(source);
    for (uint32_t i=0; i<sizeof(T); ++i) dst[i]=src[i];
    return value;
}
template<typename T> HEP_FN void Store(HEP_GM T* destination, const T& value) {
    auto* dst = reinterpret_cast<HEP_GM uint8_t*>(destination);
    auto* src = reinterpret_cast<const uint8_t*>(&value);
    for (uint32_t i=0; i<sizeof(T); ++i) dst[i]=src[i];
}
// Wire headers/routes and mapping arrays are 4-byte aligned (64-byte wire
// strides, 16-byte header, 12-byte routes, 24-byte mappings). Read their native
// fields rather than issuing the generic byte-wise GM loop. Writers still use
// the explicit metadata publication/cache protocol; this changes no layout.
HEP_FN Header Read(HEP_GM const Header* p) {
    return {p->source,p->token,p->primary,p->reserved};
}
HEP_FN Route Read(HEP_GM const Route* p) {
    return {p->rank,p->expert,p->weight};
}
HEP_FN Mapping Read(HEP_GM const Mapping* p) {
    return {p->source,p->token,p->slot,p->primary,p->expert,p->weight};
}
// Planner records are naturally aligned. Avoid the generic byte-wise HBM
// accesses in the scalar control path (20/24 byte operations per record).
HEP_FN Path Read(HEP_GM const Path* p) {
    return {p->valid,p->kind,p->helper,p->resource0,p->resource1};
}
HEP_FN Choice Read(HEP_GM const Choice* p) {
    return {p->directBytes,p->relayBytes,p->path};
}
HEP_FN void Store(HEP_GM Choice* p,const Choice& v) {
    p->directBytes=v.directBytes;p->relayBytes=v.relayBytes;p->path=v.path;
}
HEP_FN void Store(HEP_GM PlanStats* p,const PlanStats& v) {
    p->before=v.before;p->after=v.after;p->accepted=v.accepted;
    p->moves=v.moves;p->halfPeak=v.halfPeak;p->policy=v.policy;
}
struct Memory {
    HEP_GM uint8_t* send;
    HEP_GM uint8_t* recv;
    HEP_GM uint8_t* accum;
    HEP_GM uint64_t* counts;
    HEP_GM uint64_t* matrix;
    HEP_GM uint64_t* offsets;
    HEP_GM uint32_t* index;
    HEP_GM Mapping* mapping;
    HEP_GM State* state;
    HEP_GM Choice* choices;
    HEP_GM uint64_t* loads;
    HEP_GM const Path* paths;
    HEP_GM const uint32_t* capacities;
    HEP_GM const uint32_t* groups;
    HEP_GM const uint32_t* nodes = nullptr;
};
HEP_FN uint32_t TypeBytes(uint32_t type) { return type == Fp32 ? 4 : type == Bf16 ? 2 : 1; }
HEP_FN uint64_t Align64(uint64_t n) { return (n+63)/64*64; }
HEP_FN uint32_t CountPitch(Config c) { return uint32_t(Align64((uint64_t(c.world)+3)*8)/8); }
HEP_FN uint64_t ScaleBytes(Config c) { return c.dispatchType == Fp8E4m3 ? (uint64_t(c.width)+63)/64*2 : 0; }
HEP_FN uint64_t DispatchBytes(Config c) { return uint64_t(c.width)*TypeBytes(c.dispatchType); }
HEP_FN uint64_t Stride(Config c) {
    return Align64(sizeof(Header)+uint64_t(c.topk)*sizeof(Route)+DispatchBytes(c)+ScaleBytes(c));
}
HEP_FN uint64_t CombineStride(Config c) { return Align64(sizeof(Header)+uint64_t(c.width)*TypeBytes(c.combineType)); }
HEP_FN uint64_t AccumStride(Config c) { return Align64(sizeof(Header)+uint64_t(c.width)*sizeof(float)); }
HEP_FN uint64_t WireStride(Config c, uint64_t stage) { return c.matrixRecordBytes ? c.matrixRecordBytes : stage < CombinePrimary ? Stride(c) : CombineStride(c); }
HEP_FN HEP_GM Header* Head(HEP_GM uint8_t* p) { return reinterpret_cast<HEP_GM Header*>(p); }
HEP_FN HEP_GM Route* Routes(HEP_GM uint8_t* p) { return reinterpret_cast<HEP_GM Route*>(p + sizeof(Header)); }
HEP_FN HEP_GM uint8_t* DispatchData(HEP_GM uint8_t* p, Config c) { return p+sizeof(Header)+uint64_t(c.topk)*sizeof(Route); }
HEP_FN HEP_GM float* AccumValues(HEP_GM uint8_t* p) { return reinterpret_cast<HEP_GM float*>(p+sizeof(Header)); }
HEP_FN float FloatFromBits(uint32_t bits) {
    float value; auto* dst=reinterpret_cast<uint8_t*>(&value); auto* src=reinterpret_cast<const uint8_t*>(&bits);
    for(uint32_t i=0;i<4;++i) dst[i]=src[i];
    return value;
}
HEP_FN uint32_t FloatBits(float value) {
    uint32_t bits; auto* dst=reinterpret_cast<uint8_t*>(&bits); auto* src=reinterpret_cast<const uint8_t*>(&value);
    for(uint32_t i=0;i<4;++i) dst[i]=src[i];
    return bits;
}
HEP_FN uint16_t ToBf16(float value) {
    uint32_t bits=FloatBits(value);
    if((bits&0x7fffffffU)>0x7f800000U) return uint16_t((bits>>16)|0x40U);
    return uint16_t((bits+0x7fffU+((bits>>16)&1U))>>16); // round to nearest, ties to even
}
HEP_FN float LoadNumber(HEP_GM const void* data, uint64_t i, uint32_t type) {
    if(type==Fp32) return reinterpret_cast<HEP_GM const float*>(data)[i];
    return FloatFromBits(uint32_t(reinterpret_cast<HEP_GM const uint16_t*>(data)[i])<<16);
}
HEP_FN void StoreNumber(HEP_GM void* data, uint64_t i, uint32_t type, float value) {
    if(type==Fp32) reinterpret_cast<HEP_GM float*>(data)[i]=value;
    else reinterpret_cast<HEP_GM uint16_t*>(data)[i]=ToBf16(value);
}
HEP_FN void CopyBytes(HEP_GM void* to, HEP_GM const void* from, uint64_t bytes) {
    auto* dst=reinterpret_cast<HEP_GM uint8_t*>(to);
    auto* src=reinterpret_cast<HEP_GM const uint8_t*>(from);
    for(uint64_t i=0;i<bytes;++i) dst[i]=src[i];
}
HEP_FN void CopyRow(HEP_GM uint8_t* dst, HEP_GM const uint8_t* src, uint64_t size) {
    auto* a = reinterpret_cast<HEP_GM uint64_t*>(dst);
    auto* b = reinterpret_cast<HEP_GM const uint64_t*>(src);
    for (uint64_t i = 0; i < size / 8; ++i) a[i] = b[i];
}
HEP_FN void BeginPack(Config c, Memory m) {
    m.state->packed = 0;
    for (uint32_t p = 0; p < CountPitch(c); ++p) m.counts[p] = 0;
}
HEP_FN bool Reserve(Config c, Memory m, uint32_t peer) {
    if (m.state->packed >= c.capacity) { m.state->error = Capacity; return false; }
    ++m.counts[peer];
    return true;
}
HEP_FN void EndPack(Config c, Memory m, HEP_GM const uint64_t* background) {
    if (!m.state->error && background && ((background[0] >> 63) || (background[1] >> 63))) m.state->error = BadRoute;
    if (m.state->error) {
        for (uint32_t p = 0; p < c.world; ++p) m.counts[p] = 0;
        m.state->packed = 0;
    }
    m.counts[c.world] = m.state->error;
    m.counts[c.world + 1] = background ? background[0] : 0;
    m.counts[c.world + 2] = background ? background[1] : 0;
}
HEP_FN void PackDispatch(Config c, Memory m, HEP_GM const void* hidden,
    HEP_GM const int32_t* ranks, HEP_GM const int32_t* experts, HEP_GM const float* weights, HEP_GM const uint8_t* scales = nullptr) {
    m.state->error = 0; m.state->experts = 0; m.state->phase = DispatchPrimary;
    BeginPack(c, m);
    const uint64_t stride = Stride(c);
    if (c.tokens && ScaleBytes(c) && !scales) { m.state->error = BadRoute; return; }
    for (uint64_t i = 0; i < uint64_t(c.tokens) * c.topk; ++i) {
        if (ranks[i] < 0 || uint32_t(ranks[i]) >= c.world || experts[i] < 0 ||
            !(weights[i] <= 3.402823466e38F && weights[i] >= -3.402823466e38F)) {
            m.state->error = BadRoute; return;
        }
    }
    for (uint32_t peer = 0; peer < c.world; ++peer) {
        for (uint32_t t = 0; t < c.tokens; ++t) {
            int32_t first = -1;
            for (uint32_t k = 0; k < c.topk; ++k) {
                const int32_t r = ranks[uint64_t(t) * c.topk + k];
                if (m.groups[r] == m.groups[peer]) { first = r; break; }
            }
            // Keep the copy for our own group at the source, even if this
            // rank hosts no selected expert. Its fanout/gather then uses the
            // existing multipath stages; remote groups retain their first
            // selected expert as primary. No extra planning or handshake.
            if (first >= 0 && m.groups[peer] == m.groups[c.rank]) first = c.rank;
            if (first != int32_t(peer)) continue;
            if (!Reserve(c, m, peer)) return;
            auto* row = m.send + m.state->packed++ * stride;
            for (uint64_t q = 0; q < stride / 8; ++q) reinterpret_cast<HEP_GM uint64_t*>(row)[q] = 0;
            Store(Head(row), Header{c.rank, t, peer, 0});
            for (uint32_t k = 0; k < c.topk; ++k) {
                const uint64_t i = uint64_t(t) * c.topk + k;
                Store(Routes(row)+k, Route{ranks[i], experts[i], weights[i]});
            }
            CopyBytes(DispatchData(row,c), reinterpret_cast<HEP_GM const uint8_t*>(hidden)+uint64_t(t)*DispatchBytes(c), DispatchBytes(c));
            if(ScaleBytes(c)) CopyBytes(DispatchData(row,c)+DispatchBytes(c), scales+uint64_t(t)*ScaleBytes(c), ScaleBytes(c));
        }
    }
}
HEP_FN void PackExpand(Config c, Memory m) {
    m.state->phase = DispatchExpand;
    BeginPack(c, m);
    if (m.state->error) return;
    const uint64_t stride = Stride(c);
    for (uint32_t peer = 0; peer < c.world; ++peer) {
        if (m.groups[peer] != m.groups[c.rank]) continue;
        for (uint64_t i = 0; i < m.state->received; ++i) {
            auto* row = m.recv + i * stride;
            if (Head(row)->primary != c.rank) { m.state->error = BadRecord; return; }
            bool found = false;
            for (uint32_t k = 0; k < c.topk; ++k) if (Routes(row)[k].rank == int32_t(peer)) found = true;
            if (!found) continue;
            if (!Reserve(c, m, peer)) return;
            CopyRow(m.send + m.state->packed++ * stride, row, stride);
        }
    }
}
HEP_FN void Expand(Config c, Memory m, HEP_GM void* output, HEP_GM int32_t* expertIds,
    HEP_GM uint64_t* valid, HEP_GM uint8_t* scales = nullptr) {
    m.state->experts = 0; *valid = 0;
    if (ScaleBytes(c) && !scales) m.state->error = BadRoute;
    if (m.state->error) return;
    for (uint64_t i = 0; i < m.state->received; ++i) {
        auto* row = m.recv + i * Stride(c);
        const Header h = Read(Head(row));
        if (h.source >= c.world || h.token >= c.tokens || h.primary >= c.world) {
            m.state->error = BadRecord; return;
        }
        for (uint32_t k = 0; k < c.topk; ++k) {
            const Route r = Read(Routes(row)+k);
            if (r.rank != int32_t(c.rank)) continue;
            if (m.state->experts >= c.capacity) { m.state->error = Capacity; return; }
            const uint64_t out = m.state->experts++;
            Store(m.mapping+out, Mapping{h.source, h.token, k, h.primary, r.expert, r.weight});
            expertIds[out] = r.expert;
            CopyBytes(reinterpret_cast<HEP_GM uint8_t*>(output)+out*DispatchBytes(c), DispatchData(row,c), DispatchBytes(c));
            if(ScaleBytes(c)) CopyBytes(scales+out*ScaleBytes(c), DispatchData(row,c)+DispatchBytes(c), ScaleBytes(c));
        }
    }
    *valid = m.state->experts;
}
HEP_FN void ResetIndex(Config c, Memory m) {
    for (uint64_t i = 0; i < uint64_t(c.world) * c.tokens; ++i) m.index[i] = 0;
}
HEP_FN uint32_t Accumulator(Config c, Memory m, Header h, uint32_t& used) {
    if (h.source >= c.world || h.token >= c.tokens || h.primary >= c.world) {
        m.state->error = BadRecord; return 0;
    }
    const uint64_t key = uint64_t(h.source) * c.tokens + h.token;
    if (!m.index[key]) {
        if (used >= c.capacity) { m.state->error = Capacity; return 0; }
        m.index[key] = ++used;
        auto* row = m.accum + uint64_t(used - 1) * AccumStride(c);
        for (uint64_t q = 0; q < AccumStride(c) / 8; ++q) reinterpret_cast<HEP_GM uint64_t*>(row)[q] = 0;
        Store(Head(row), h);
    }
    return m.index[key] - 1;
}
HEP_FN void PackAccum(Config c, Memory m, uint32_t used, bool toSource) {
    for (uint32_t peer = 0; peer < c.world; ++peer) {
        for (uint32_t i = 0; i < used; ++i) {
            auto* row = m.accum + uint64_t(i) * AccumStride(c);
            if ((toSource ? Head(row)->source : Head(row)->primary) != peer) continue;
            if (!Reserve(c, m, peer)) return;
            auto* wire = m.send + m.state->packed++ * CombineStride(c);
            for(uint64_t q=0;q<CombineStride(c)/8;++q) reinterpret_cast<HEP_GM uint64_t*>(wire)[q]=0;
            Store(Head(wire), Read(Head(row)));
            for(uint32_t j=0;j<c.width;++j) StoreNumber(wire+sizeof(Header),j,c.combineType,AccumValues(row)[j]);
        }
    }
}
HEP_FN void PackCombine(Config c, Memory m, HEP_GM const void* output, bool weighted) {
    m.state->phase = CombinePrimary;
    BeginPack(c, m); ResetIndex(c, m);
    if (m.state->error) return;
    uint32_t used = 0;
    for (uint64_t i = 0; i < m.state->experts; ++i) {
        const Mapping map = Read(m.mapping+i);
        Header h{map.source, map.token, map.primary, 0};
        const uint32_t a = Accumulator(c, m, h, used);
        if (m.state->error) return;
        auto* values = AccumValues(m.accum + uint64_t(a) * AccumStride(c));
        const float weight = weighted ? 1.0F : map.weight;
        for (uint32_t j = 0; j < c.width; ++j) values[j] += LoadNumber(output,i*c.width+j,c.combineType)*weight;
    }
    PackAccum(c, m, used, false);
}
HEP_FN void PackReturn(Config c, Memory m) {
    m.state->phase = CombineReturn;
    BeginPack(c, m); ResetIndex(c, m);
    if (m.state->error) return;
    uint32_t used = 0;
    for (uint64_t i = 0; i < m.state->received; ++i) {
        auto* row = m.recv + i * CombineStride(c);
        const Header h = Read(Head(row));
        if (h.primary != c.rank) { m.state->error = BadRecord; return; }
        uint32_t a = Accumulator(c, m, h, used);
        if (m.state->error) return;
        auto* values = AccumValues(m.accum + uint64_t(a) * AccumStride(c));
        for (uint32_t j = 0; j < c.width; ++j) values[j] += LoadNumber(row+sizeof(Header),j,c.combineType);
    }
    PackAccum(c, m, used, true);
}
HEP_FN void Finish(Config c, Memory m, HEP_GM void* output) {
    for (uint64_t i = 0; i < uint64_t(c.tokens) * c.width; ++i) StoreNumber(output,i,c.combineType,0);
    if (m.state->error) return;
    // Every successful dispatch packs >=T records, hence capacity>=T. Guard before scratch reuse.
    if(c.capacity<c.tokens) { m.state->error=Capacity; return; }
    auto* sums=reinterpret_cast<HEP_GM float*>(m.accum);
    for(uint64_t i=0;i<uint64_t(c.tokens)*c.width;++i) sums[i]=0;
    for (uint64_t i = 0; i < m.state->received; ++i) {
        auto* row = m.recv + i * CombineStride(c);
        const Header h = Read(Head(row));
        if (h.source != c.rank || h.token >= c.tokens) { m.state->error = BadRecord; return; }
        for (uint32_t j = 0; j < c.width; ++j) sums[uint64_t(h.token)*c.width+j] += LoadNumber(row+sizeof(Header),j,c.combineType);
    }
    for(uint64_t i=0;i<uint64_t(c.tokens)*c.width;++i) StoreNumber(output,i,c.combineType,sums[i]);
}
HEP_FN uint64_t Time(uint64_t bytes, uint32_t capacity) {
    if (!capacity) return bytes ? ~uint64_t{0} : 0;
    const uint64_t limit = ~uint64_t{0};
    const uint64_t quotient = bytes / capacity;
    const uint64_t tail = (bytes % capacity * 1000 + capacity - 1) / capacity;
    if (quotient > (limit-tail)/1000) return limit;
    return quotient*1000+tail;
}
HEP_FN uint64_t Max(uint64_t a, uint64_t b) { return a > b ? a : b; }
// Inverse of Time(): largest byte load whose rounded service score <= target.
// Saturating arithmetic also handles high external background budgets.
HEP_FN uint64_t ByteBudget(uint64_t target,uint32_t capacity) {
    const uint64_t limit=~uint64_t{0};
    const uint64_t tail=(target%1000)*capacity/1000;
    if(capacity && target/1000>(limit-tail)/capacity) return limit;
    return target/1000*capacity+tail;
}
HEP_FN bool InPlanNode(Config c,Memory m,uint32_t r) {
    return !m.nodes || m.nodes[r]==m.nodes[c.rank];
}
HEP_FN bool NodeLocal(Config c,Memory m,uint32_t s,uint32_t d) {
    return InPlanNode(c,m,s)&&InPlanNode(c,m,d);
}
HEP_FN uint64_t ResourcePeak(Config c,Memory m) {
    uint64_t peak=0;
    for(uint32_t s=0;s<c.world;++s) if(InPlanNode(c,m,s)) {
        for(uint32_t d=0;d<c.world;++d) if(InPlanNode(c,m,d)) {
            const auto r=s*c.world+d;
            peak=Max(peak,Time(m.loads[r],m.capacities[r]));
        }
        for(uint32_t p=0;p<2;++p) {
            const auto r=c.world*c.world+2*s+p;
            peak=Max(peak,Time(m.loads[r],m.capacities[r]));
        }
    }
    return peak;
}
// Reconstruct loads from the shared whole-EP matrix, but optimize ONLY this
// physical node. Cross-node traffic and background occupy its TX/RX ports;
// unrelated remote-node peaks must not veto a locally beneficial plan.
HEP_FN void DirectPlan(Config c,Memory m,bool resources) {
    if(resources) {
        for(uint32_t r=0;r<c.resources;++r) m.loads[r]=0;
        for(uint32_t s=0;s<c.world;++s) {
            m.loads[c.world*c.world+2*s]=m.matrix[uint64_t(s)*CountPitch(c)+c.world+1];
            m.loads[c.world*c.world+2*s+1]=m.matrix[uint64_t(s)*CountPitch(c)+c.world+2];
        }
    }
    for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) {
        const uint64_t f=uint64_t(s)*c.world+d;
        const uint64_t bytes=m.state->error?0:m.matrix[uint64_t(s)*CountPitch(c)+d]*WireStride(c,m.state->phase);
        Store(m.choices+f,Choice{bytes,0,0});
        if(s==d||!resources) continue;
        const auto base=Read(m.paths+f*c.maxPaths);
        m.loads[base.resource0]+=bytes;
        if(base.resource1!=base.resource0) m.loads[base.resource1]+=bytes;
    }
}
// A fixed-ratio baseline on the registered topology: use the first valid
// alternate per flow (catalog order), moving half rounded DOWN to 64 bytes.
// An unavailable alternate remains direct. This is not a fabricated port map.
HEP_FN void HalfPlan(Config c,Memory m) {
    for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) {
        if(s==d||!NodeLocal(c,m,s,d)) continue;
        const uint64_t f=uint64_t(s)*c.world+d;
        const auto bytes=m.choices[f].directBytes;
        const uint64_t move=bytes/128*64;
        if(!move) continue;
        for(uint32_t p=1;p<c.maxPaths;++p) {
            const auto alt=Read(m.paths+f*c.maxPaths+p);
            if(!alt.valid) continue;
            const auto base=Read(m.paths+f*c.maxPaths);
            m.loads[base.resource0]-=move;
            if(base.resource1!=base.resource0) m.loads[base.resource1]-=move;
            m.loads[alt.resource0]+=move;
            if(alt.resource1!=alt.resource0) m.loads[alt.resource1]+=move;
            Store(m.choices+f,Choice{bytes-move,move,p});break;
        }
    }
}
HEP_FN bool TryGlobalTarget(Config c,Memory m,uint64_t target) {
    // A complete node-wide candidate is evaluated before publication to CCU.
    // Rank order is deterministic; a greedy failure is NOT an infeasibility proof.
    for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) {
        if(s==d||!NodeLocal(c,m,s,d)) continue;
        const uint64_t f=uint64_t(s)*c.world+d;
        const auto base=Read(m.paths+f*c.maxPaths);
        const auto bytes=m.choices[f].directBytes;
        if(!bytes) continue;
        uint64_t need=0;
        const uint32_t baseResources[2]={base.resource0,base.resource1};
        for(uint32_t j=0;j<2;++j) {
            const auto r=baseResources[j];
            const auto budget=ByteBudget(target,m.capacities[r]);
            if(m.loads[r]>budget) need=Max(need,m.loads[r]-budget);
        }
        if(!need) continue;
        if(need>bytes) return false;
        const uint64_t move=(need/64+(need%64!=0))*64;
        if(move>bytes) return false;
        uint64_t best=~uint64_t{0};uint32_t chosen=0;
        for(uint32_t p=1;p<c.maxPaths;++p) {
            const auto alt=Read(m.paths+f*c.maxPaths+p);
            if(!alt.valid) continue;
            const uint32_t rs[4]={base.resource0,base.resource1,alt.resource0,alt.resource1};
            bool fits=true;uint64_t score=0;
            for(uint32_t j=0;j<4;++j) {
                const auto r=rs[j];uint64_t next=m.loads[r];
                if(r==base.resource0||r==base.resource1) next-=move;
                if(r==alt.resource0||r==alt.resource1) {
                    if(next>~uint64_t{0}-move) {fits=false;break;}
                    next+=move;
                }
                const auto t=Time(next,m.capacities[r]);
                if(t>target) {fits=false;break;}
                score=Max(score,t);
            }
            if(fits&&(!chosen||score<best)) {chosen=p;best=score;}
        }
        if(!chosen) return false;
        const auto alt=Read(m.paths+f*c.maxPaths+chosen);
        m.loads[base.resource0]-=move;
        if(base.resource1!=base.resource0) m.loads[base.resource1]-=move;
        m.loads[alt.resource0]+=move;
        if(alt.resource1!=alt.resource0) m.loads[alt.resource1]+=move;
        Store(m.choices+f,Choice{bytes-move,move,chosen});
    }
    // Includes every local L0 edge and local TX/RX port, with fixed traffic.
    return ResourcePeak(c,m)<=target;
}
// Fast path: independent direct L0 edges plus one shared L1 TX/RX pair per
// source/destination. Different endpoint channels sharing those resources are
// equivalent here. Any helper/cross-linked alternative uses the general solver.
HEP_FN bool L1WaterShape(Config c,Memory m) {
    for(uint32_t s=0;s<c.world;++s) if(InPlanNode(c,m,s))
        for(uint32_t d=0;d<c.world;++d) if(s!=d&&InPlanNode(c,m,d)) {
            const uint64_t f=uint64_t(s)*c.world+d;
            const auto base=Read(m.paths+f*c.maxPaths);
            if(base.resource0!=f||base.resource1!=f) return false;
            uint32_t chosen=0;
            for(uint32_t p=1;p<c.maxPaths;++p) {
                const auto alt=Read(m.paths+f*c.maxPaths+p);
                if(!alt.valid) continue;
                if(alt.resource0!=c.world*c.world+2*s||alt.resource1!=c.world*c.world+2*d+1) return false;
                if(!chosen) chosen=p;
            }
            m.choices[f].path=chosen;
        }
    return true;
}
// A water level T leaves min(bytes, direct_capacity*T) on each direct edge.
// Move ONLY the excess (rounded up to 64B) onto L1. This is the minimum L1
// load possible at T, so TX/RX feasibility is exact for L1WaterShape. No full
// world-resource reset or helper search per trial. loads retain fixed traffic.
HEP_FN bool TryL1Water(Config c,Memory m,uint64_t target,uint64_t* peak) {
    uint64_t result=0;
    for(uint32_t s=0;s<c.world;++s) if(InPlanNode(c,m,s)) {
        const auto tx=c.world*c.world+2*s;
        auto load=m.loads[tx];
        const auto budget=ByteBudget(target,m.capacities[tx]);
        if(load>budget) return false;
        for(uint32_t d=0;d<c.world;++d) if(s!=d&&InPlanNode(c,m,d)) {
            const uint64_t f=uint64_t(s)*c.world+d;
            const uint64_t bytes=m.matrix[uint64_t(s)*CountPitch(c)+d]*WireStride(c,m.state->phase);
            const auto directBudget=ByteBudget(target,m.capacities[f]);
            const auto excess=bytes>directBudget?bytes-directBudget:0;
            const uint64_t move=(excess/64+(excess%64!=0))*64;
            if(move>bytes||(move&&!m.choices[f].path)||move>budget-load) return false;
            m.choices[f].directBytes=bytes-move;m.choices[f].relayBytes=move;
            load+=move;result=Max(result,Time(bytes-move,m.capacities[f]));
        }
        result=Max(result,Time(load,m.capacities[tx]));
    }
    for(uint32_t d=0;d<c.world;++d) if(InPlanNode(c,m,d)) {
        const auto rx=c.world*c.world+2*d+1;
        auto load=m.loads[rx];const auto budget=ByteBudget(target,m.capacities[rx]);
        if(load>budget) return false;
        for(uint32_t s=0;s<c.world;++s) if(s!=d&&InPlanNode(c,m,s)) {
            const auto move=m.choices[uint64_t(s)*c.world+d].relayBytes;
            if(move>budget-load) return false;
            load+=move;
        }
        result=Max(result,Time(load,m.capacities[rx]));
    }
    *peak=result;return true;
}
HEP_FN void L1WaterPlan(Config c,Memory m,PlanStats* report) {
    uint64_t low=0,high=report->after,peak=0;
    // Eight trials bound the target interval by initial_upper/256. Discrete
    // byte alignment is included in feasibility, not rounded after selection.
    for(uint32_t i=0;i<8&&high>low;++i) {
        const uint64_t target=low+(high-low)/2;
        if(TryL1Water(c,m,target,&peak)) high=peak;
        else low=target+1;
    }
    // Re-run the feasible upper endpoint: the last trial may have failed and
    // left a partial plan. Never publish it. Baseline upper is always feasible.
    if(!TryL1Water(c,m,high,&peak)) return;
    if(peak>=report->after) return;
    report->after=peak;report->policy=2;
    for(uint32_t s=0;s<c.world;++s) if(InPlanNode(c,m,s))
        for(uint32_t d=0;d<c.world;++d) if(s!=d&&InPlanNode(c,m,d)) {
            const uint64_t f=uint64_t(s)*c.world+d;const auto move=m.choices[f].relayBytes;
            m.loads[f]-=move;
            m.loads[c.world*c.world+2*s]+=move;
            m.loads[c.world*c.world+2*d+1]+=move;
            if(!move) m.choices[f].path=0;
        }
}

HEP_FN void PreparePlan(Config c,Memory m) {
    const uint32_t pitch = CountPitch(c);
    for (uint32_t s = 0; s < c.world; ++s)
        if (m.matrix[uint64_t(s) * pitch + c.world]) m.state->error = Max(m.state->error, m.matrix[uint64_t(s) * pitch + c.world]);
    uint64_t received = 0, sendOffset = 0;
    for (uint32_t p = 0; p < c.world; ++p) {
        m.offsets[p] = sendOffset;
        m.offsets[c.world + p] = received;
        sendOffset += m.matrix[uint64_t(c.rank) * pitch + p];
        received += m.matrix[uint64_t(p) * pitch + c.rank];
    }
    // Global overflow checking makes all ranks take the same zero-payload path.
    for (uint32_t d = 0; d < c.world; ++d) {
        uint64_t total = 0;
        for (uint32_t s = 0; s < c.world; ++s) total += m.matrix[uint64_t(s) * pitch + d];
        if (total > c.capacity) m.state->error = Max(m.state->error, Capacity);
    }
    m.state->received = m.state->error ? 0 : received;
}
HEP_FN void PlanRoutes(Config c, Memory m, bool multipath, HEP_GM PlanStats* stats) {
    DirectPlan(c,m,multipath);
    PlanStats report{};
    if(multipath) {
        report.before=ResourcePeak(c,m);report.after=report.before;
        HalfPlan(c,m);report.halfPeak=ResourcePeak(c,m);
        if(!m.state->error&&report.halfPeak<report.before) {
            report.after=report.halfPeak;report.policy=1;
        }
        DirectPlan(c,m,true);
        const bool water=!m.state->error&&report.before&&L1WaterShape(c,m);
        if(water) L1WaterPlan(c,m,&report);
        // General helper graph: deterministic bounded target heuristic. A
        // greedy failure is not a proof of infeasibility on this graph.
        if(!water&&!m.state->error&&report.before) for(uint32_t divisor=2;divisor<=64;divisor*=2) {
            const uint64_t target=report.before-report.before/divisor;
            if(target>=report.before) continue;
            DirectPlan(c,m,true);
            if(TryGlobalTarget(c,m,target)) {
                const auto after=ResourcePeak(c,m);
                if(after<report.after) {report.after=after;report.policy=2;}
                break;
            }
        }
        // Rebuild only the selected complete plan; no partial trial is published.
        if(report.policy!=2) {
            DirectPlan(c,m,true);
            if(report.policy==1) HalfPlan(c,m);
        }
        report.accepted=report.policy!=0;
        for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) {
            const auto x=Read(m.choices+uint64_t(s)*c.world+d);
            if(x.relayBytes) {
                ++report.moves;
                if(s==c.rank) {m.state->relayBytes+=x.relayBytes;++m.state->relayFlows;}
            }
        }
    }
    if(stats) Store(stats,report);

}
HEP_FN void Plan(Config c,Memory m,bool multipath=true,HEP_GM PlanStats* stats=nullptr) {
    PreparePlan(c,m);PlanRoutes(c,m,multipath,stats);
}
} // namespace hep
