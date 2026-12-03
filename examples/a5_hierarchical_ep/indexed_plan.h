#pragma once
#include "parallel.h"
namespace hep {
constexpr uint32_t MetaCores=16, MetaTopK=16;
HEP_FN uint32_t MetaPitch(Config c) {return (c.world+63)/64*64;}
// Multi-core writers may own neighboring words in a cache line. Device builds
// use DCache-bypassing stores, never scalar writeback of a neighbor's bytes.
template<class T> HEP_FN void MetaPut(HEP_GM T* dst,const T& value) {
#ifdef HEP_DEVICE_META
    static_assert(sizeof(T)%4==0,"metadata word size");
    auto* d=reinterpret_cast<HEP_GM uint32_t*>(dst);
    auto* v=reinterpret_cast<const uint8_t*>(&value);
    for(uint32_t i=0;i<sizeof(T)/4;++i) {
        uint32_t word=0;__builtin_memcpy(&word,v+i*4,4);
        AscendC::WriteGmBypassDCache(d+i,word);
    }
#elif defined(HEP_TEST_META_PUT)
    HEP_TEST_META_PUT(dst,value);
#else
    *dst=value;
#endif
}
HEP_FN void InsertRow(uint32_t* rows,uint32_t& count,uint32_t row) {
    uint32_t j=count++;
    while(j&&rows[j-1]>row) {rows[j]=rows[j-1];--j;}
    rows[j]=row;
}
// Dispatch send order is peer-major, then contiguous worker/input order.
// Transposed counts preserve this exact row order on the return journey.
struct ReverseMap {
    HEP_GM uint32_t *head,*next;
    HEP_GM Header* headers;
};
struct IndexedPlan {
    ReverseMap primary,secondary,final;
    HEP_GM uint64_t *bins,*starts,*sizes,*errors;
};
struct IndexedOffsets {
    uint64_t heads[3],next[3],headers[2],bins,starts,sizes,errors,bytes;
};
HEP_FN uint64_t IndexedTake(uint64_t& at,uint64_t bytes) {auto start=at;at+=(bytes+511)/512*512;return start;}
HEP_FN IndexedOffsets IndexedLayout(Config c) {
    IndexedOffsets l{};uint64_t at=0;
    for(uint32_t i=0;i<3;++i) {
        l.heads[i]=IndexedTake(at,uint64_t(c.capacity)*4);
        l.next[i]=IndexedTake(at,uint64_t(c.capacity)*4);
        if(i<2) l.headers[i]=IndexedTake(at,uint64_t(c.capacity)*sizeof(Header));
    }
    l.bins=IndexedTake(at,uint64_t(MetaCores)*MetaPitch(c)*8);
    l.starts=IndexedTake(at,uint64_t(MetaCores)*MetaPitch(c)*8);
    l.sizes=IndexedTake(at,32);l.errors=IndexedTake(at,MetaCores*64*8);
    l.bytes=at;return l;
}
HEP_FN IndexedPlan IndexedMemory(Config c,uint64_t address) {
    const auto l=IndexedLayout(c);IndexedPlan p{};
    ReverseMap* maps[3]={&p.primary,&p.secondary,&p.final};
    for(uint32_t i=0;i<3;++i) {
        maps[i]->head=reinterpret_cast<HEP_GM uint32_t*>(address+l.heads[i]);
        maps[i]->next=reinterpret_cast<HEP_GM uint32_t*>(address+l.next[i]);
        maps[i]->headers=i<2?reinterpret_cast<HEP_GM Header*>(address+l.headers[i]):nullptr;
    }
    p.bins=reinterpret_cast<HEP_GM uint64_t*>(address+l.bins);
    p.starts=reinterpret_cast<HEP_GM uint64_t*>(address+l.starts);
    p.sizes=reinterpret_cast<HEP_GM uint64_t*>(address+l.sizes);
    p.errors=reinterpret_cast<HEP_GM uint64_t*>(address+l.errors);
    return p;
}
HEP_FN uint64_t RowBegin(uint64_t n,uint32_t core,uint32_t cores) {return n*core/cores;}
HEP_FN void MetaError(IndexedPlan p,uint32_t core,uint32_t error) {p.errors[core*64]=error;}
HEP_FN void ClearBins(Config c,IndexedPlan p,uint32_t core) {
    p.errors[core*64]=0;
    for(uint32_t peer=0;peer<c.world;++peer) p.bins[uint64_t(core)*MetaPitch(c)+peer]=0;
}
HEP_FN bool PrimaryFor(Config c,Memory m,HEP_GM const int32_t* ranks,uint32_t t,uint32_t k,uint32_t* primary,bool singleGroup=false) {
    const auto rank=uint32_t(ranks[uint64_t(t)*c.topk+k]);
    if(singleGroup) {
        for(uint32_t before=0;before<k;++before)
            if(ranks[uint64_t(t)*c.topk+before]==int32_t(rank)) return false;
        *primary=rank;return true;
    }
    for(uint32_t before=0;before<k;++before)
        if(m.groups[ranks[uint64_t(t)*c.topk+before]]==m.groups[rank]) return false;
    *primary=m.groups[rank]==m.groups[c.rank]?c.rank:rank;
    return true;
}
HEP_FN void CountPrimary(Config c,Memory m,IndexedPlan p,HEP_GM const int32_t* ranks,
    HEP_GM const int32_t* experts,HEP_GM const float* weights,bool scales,uint32_t core,uint32_t cores,bool singleGroup=false) {
    ClearBins(c,p,core);
    if(c.topk>MetaTopK) {MetaError(p,core,BadRoute);return;}
    if(c.tokens&&ScaleBytes(c)&&!scales) {MetaError(p,core,BadRoute);return;}
    for(uint32_t t=RowBegin(c.tokens,core,cores);t<RowBegin(c.tokens,core+1,cores);++t) {
        for(uint32_t k=0;k<c.topk;++k) {
            const auto i=uint64_t(t)*c.topk+k;
            if(ranks[i]<0||uint32_t(ranks[i])>=c.world||experts[i]<0||
               !(weights[i]<=3.402823466e38F&&weights[i]>=-3.402823466e38F)) {
                MetaError(p,core,BadRoute);return;
            }
        }
        for(uint32_t k=0;k<c.topk;++k) {
            uint32_t peer=0;
            if(PrimaryFor(c,m,ranks,t,k,&peer,singleGroup)) ++p.bins[uint64_t(core)*MetaPitch(c)+peer];
        }
    }
}
// A small cores x world prefix; no token/record scan on core 0.
HEP_FN void PrefixMeta(Config c,Memory m,IndexedPlan p,uint32_t cores,uint32_t stage,bool experts=false) {
    m.state->phase=stage;BeginPack(c,m);
    for(uint32_t core=0;core<cores;++core) if(p.errors[core*64]) m.state->error=p.errors[core*64];
    if(m.state->error) return;
    uint64_t total=0;
    for(uint32_t peer=0;peer<c.world;++peer) {
        const auto start=total;
        for(uint32_t core=0;core<cores;++core) {
            const auto at=uint64_t(core)*MetaPitch(c)+peer;
            p.starts[at]=total;total+=p.bins[at];
            p.bins[at]=p.starts[at]; // private emission cursor
        }
        m.counts[peer]=total-start;
    }
    if(total>c.capacity) {m.state->error=Capacity;return;}
    if(experts) m.state->experts=total;
    else m.state->packed=total;
}
HEP_FN void EmitPrimary(Config c,Memory m,Work w,IndexedPlan p,HEP_GM const int32_t* ranks,
    HEP_GM const int32_t* experts,HEP_GM const float* weights,uint32_t core,uint32_t cores,bool singleGroup=false) {
    if(m.state->error) return;
    for(uint32_t t=RowBegin(c.tokens,core,cores);t<RowBegin(c.tokens,core+1,cores);++t) {
        uint32_t rows[MetaTopK],n=0;
        // Sort <=16 row IDs locally; avoid a GM read-after-write chain.
        for(uint32_t k0=0;k0<c.topk;++k0) {
            uint32_t peer=0;
            if(!PrimaryFor(c,m,ranks,t,k0,&peer,singleGroup)) continue;
            const uint32_t out=uint32_t(p.bins[uint64_t(core)*MetaPitch(c)+peer]++);
            MetaPut(w.task+out,t);InsertRow(rows,n,out);
            auto* row=m.send+uint64_t(out)*Stride(c);
            MetaPut(Head(row),Header{c.rank,t,singleGroup?c.rank:peer,0});
            for(uint32_t k=0;k<c.topk;++k) {
                const auto i=uint64_t(t)*c.topk+k;
                MetaPut(Routes(row)+k,Route{ranks[i],experts[i],weights[i]});
            }
        }
        MetaPut(p.final.head+t,n?rows[0]:End);
        for(uint32_t j=0;j<n;++j) MetaPut(p.final.next+rows[j],j+1<n?rows[j+1]:End);
    }
}
HEP_FN bool UniqueFanout(Config c,Memory m,HEP_GM uint8_t* row,uint32_t k) {
    const auto peer=Routes(row)[k].rank;
    if(m.groups[peer]!=m.groups[c.rank]) return false;
    for(uint32_t j=0;j<k;++j) if(Routes(row)[j].rank==peer) return false;
    return true;
}
HEP_FN void CountFanout(Config c,Memory m,IndexedPlan p,uint32_t core,uint32_t cores) {
    ClearBins(c,p,core);
    for(uint32_t i=RowBegin(m.state->received,core,cores);i<RowBegin(m.state->received,core+1,cores);++i) {
        auto* row=m.recv+uint64_t(i)*Stride(c);const auto h=Read(Head(row));
        if(h.primary!=c.rank||h.source>=c.world||h.token>=c.tokens) {MetaError(p,core,BadRecord);return;}
        for(uint32_t k=0;k<c.topk;++k)
            if(Routes(row)[k].rank<0||uint32_t(Routes(row)[k].rank)>=c.world) {MetaError(p,core,BadRecord);return;}
        for(uint32_t k=0;k<c.topk;++k)
            if(UniqueFanout(c,m,row,k)) ++p.bins[uint64_t(core)*MetaPitch(c)+Routes(row)[k].rank];
    }
}
HEP_FN void EmitFanout(Config c,Memory m,Work w,IndexedPlan p,uint32_t core,uint32_t cores) {
    if(m.state->error) return;
    for(uint32_t i=RowBegin(m.state->received,core,cores);i<RowBegin(m.state->received,core+1,cores);++i) {
        auto* row=m.recv+uint64_t(i)*Stride(c);
        MetaPut(p.secondary.headers+i,Read(Head(row)));
        uint32_t rows[MetaTopK],n=0;
        for(uint32_t k=0;k<c.topk;++k) {
            if(!UniqueFanout(c,m,row,k)) continue;
            const uint32_t peer=uint32_t(Routes(row)[k].rank);
            const uint32_t out=uint32_t(p.bins[uint64_t(core)*MetaPitch(c)+peer]++);
            MetaPut(w.task+out,i);
            InsertRow(rows,n,out);
        }
        MetaPut(p.secondary.head+i,n?rows[0]:End);
        for(uint32_t j=0;j<n;++j) MetaPut(p.secondary.next+rows[j],j+1<n?rows[j+1]:End);
    }
}
HEP_FN void CountExperts(Config c,Memory m,IndexedPlan p,bool scales,uint32_t core,uint32_t cores) {
    ClearBins(c,p,core);
    if(ScaleBytes(c)&&!scales) {MetaError(p,core,BadRoute);return;}
    uint64_t count=0;
    for(uint32_t i=RowBegin(m.state->received,core,cores);i<RowBegin(m.state->received,core+1,cores);++i) {
        auto* row=m.recv+uint64_t(i)*Stride(c);const auto h=Read(Head(row));
        if(h.source>=c.world||h.token>=c.tokens||h.primary>=c.world) {MetaError(p,core,BadRecord);return;}
        for(uint32_t k=0;k<c.topk;++k) if(Routes(row)[k].rank==int32_t(c.rank)) ++count;
    }
    p.bins[uint64_t(core)*MetaPitch(c)]=count;
}
HEP_FN void EmitExperts(Config c,Memory m,Work w,IndexedPlan p,HEP_GM int32_t* ids,uint32_t core,uint32_t cores) {
    if(m.state->error) return;
    uint32_t out=uint32_t(p.starts[uint64_t(core)*MetaPitch(c)]);
    for(uint32_t i=RowBegin(m.state->received,core,cores);i<RowBegin(m.state->received,core+1,cores);++i) {
        auto* row=m.recv+uint64_t(i)*Stride(c);const auto h=Read(Head(row));
        MetaPut(p.primary.headers+i,h);
        const uint32_t first=out;
        for(uint32_t k=0;k<c.topk;++k) {
            const auto route=Read(Routes(row)+k);
            if(route.rank!=int32_t(c.rank)) continue;
            MetaPut(m.mapping+out,Mapping{h.source,h.token,k,h.primary,route.expert,route.weight});
            MetaPut(ids+out,route.expert);MetaPut(w.task+out,i);
            // Each bypass-written word must have only one store before the
            // phase DSB. st_dev WAW completion need not follow issue order:
            // writing End first then replacing it can leave a truncated list.
            if(out!=first) MetaPut(p.primary.next+out-1,out);
            ++out;
        }
        MetaPut(p.primary.head+i,out==first?End:first);
        if(out!=first) MetaPut(p.primary.next+out-1,End);
    }
}
HEP_FN Work ReverseWork(Work scratch,ReverseMap map) {return {scratch.task,map.head,nullptr,map.next,0};}
HEP_FN void BeginReverse(Config c,Memory m,IndexedPlan p,bool secondary,HEP_GM const uint64_t* cache,
    uint64_t cachedEpoch,uint64_t dispatchEpoch) {
    m.state->phase=secondary?CombineReturn:CombinePrimary;BeginPack(c,m);
    // A cancelled earlier exchange has no normal payload/count contract.
    // Keep its error while still participating in the remaining rendezvous.
    if(m.state->error) return;
    if(cachedEpoch!=dispatchEpoch) {m.state->error=BadRecord;return;}
    for(uint32_t peer=0;peer<c.world;++peer) {
        m.counts[peer]=cache[uint64_t(peer)*CountPitch(c)+c.rank];m.state->packed+=m.counts[peer];
    }
    if(m.state->packed!=p.sizes[secondary?0:1]||m.state->packed>c.capacity) m.state->error=BadRecord;
}
HEP_FN void ValidateReverseOutput(Memory m,uint64_t expectedRows) {
    // Error/control propagation deliberately suppresses payload. A truncated
    // receive after cancellation must not overwrite the original error.
    if(!m.state->error&&m.state->received!=expectedRows) m.state->error=BadRecord;
}
HEP_FN void EmitReverse(Config c,Memory m,Work w,ReverseMap map,uint32_t core,uint32_t cores) {
    if(m.state->error) return;
    for(uint32_t i=RowBegin(m.state->packed,core,cores);i<RowBegin(m.state->packed,core+1,cores);++i) {
        MetaPut(w.task+i,i);MetaPut(Head(m.send+uint64_t(i)*CombineStride(c)),Read(map.headers+i));
    }
}
} // namespace hep
