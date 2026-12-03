#pragma once
#include "core.h"
namespace hep {
constexpr uint32_t End = UINT32_MAX;
// Descriptor preparation is serial. Its cost must be measured independently
// of the vector payload; GM index/list traffic can dominate at large batches.
// Each worker owns disjoint 512-byte output intervals, including tail rows.
// No floating-point atomics; contributor order is identical at every core tier.
struct Work {
    HEP_GM uint32_t *task, *head, *tail, *next;
    uint32_t used;
};
HEP_FN uint64_t Min(uint64_t a,uint64_t b) { return a<b?a:b; }
HEP_FN uint64_t WorkBegin(uint64_t bytes,uint32_t core,uint32_t cores) {
    const uint64_t blocks=(bytes+511)/512;
    return Min(bytes,(blocks*core/cores)*512);
}
HEP_FN void Zero(HEP_GM uint8_t* p,uint64_t bytes) {
    for(uint64_t i=0;i<bytes;++i) p[i]=0;
}
HEP_FN void SegmentCopy(HEP_GM uint8_t* dst,HEP_GM const uint8_t* src,
    uint64_t offset,uint64_t size,uint64_t begin,uint64_t end) {
    const uint64_t a=Max(offset,begin),b=Min(offset+size,end);
    if(a<b) CopyBytes(dst+a,src+a-offset,b-a);
}
HEP_FN void SegmentZero(HEP_GM uint8_t* dst,uint64_t offset,uint64_t size,uint64_t begin,uint64_t end) {
    const uint64_t a=Max(offset,begin),b=Min(offset+size,end);
    if(a<b) Zero(dst+a,b-a);
}
HEP_FN void PrepareDispatch(Config c,Memory m,Work w,HEP_GM const int32_t* ranks,
    HEP_GM const int32_t* experts,HEP_GM const float* weights,bool hasScale) {
    m.state->phase=DispatchPrimary;m.state->experts=0;BeginPack(c,m);
    if(m.state->error) return;
    if(c.tokens&&ScaleBytes(c)&&!hasScale) {m.state->error=BadRoute;return;}
    for(uint64_t i=0;i<uint64_t(c.tokens)*c.topk;++i)
        if(ranks[i]<0||uint32_t(ranks[i])>=c.world||experts[i]<0||
           !(weights[i]<=3.402823466e38F&&weights[i]>=-3.402823466e38F)) {m.state->error=BadRoute;return;}
    for(uint32_t peer=0;peer<c.world;++peer) for(uint32_t t=0;t<c.tokens;++t) {
        int32_t first=-1;
        for(uint32_t k=0;k<c.topk;++k) {
            const auto rank=ranks[uint64_t(t)*c.topk+k];
            if(m.groups[rank]==m.groups[peer]) {first=rank;break;}
        }
        // Source-owned primary for the source's group, including hot routes
        // with no expert on the source. Remote group deduplication is unchanged.
        if(first>=0&&m.groups[peer]==m.groups[c.rank]) first=c.rank;
        if(first!=int32_t(peer)) continue;
        if(!Reserve(c,m,peer)) return;
        const auto out=m.state->packed++;
        w.task[out]=t;
        auto* row=m.send+out*Stride(c);
        Store(Head(row),Header{c.rank,t,peer,0});
        for(uint32_t k=0;k<c.topk;++k) {
            const auto i=uint64_t(t)*c.topk+k;
            Store(Routes(row)+k,Route{ranks[i],experts[i],weights[i]});
        }
    }
}
HEP_FN void CopyDispatch(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    HEP_GM const uint8_t* scales,uint32_t core,uint32_t cores) {
    if(m.state->error) return;
    const auto stride=Stride(c),bytes=m.state->packed*stride;
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/stride;row<m.state->packed&&row*stride<end;++row) {
        const uint64_t data=row*stride+sizeof(Header)+uint64_t(c.topk)*sizeof(Route);
        SegmentCopy(m.send,input+uint64_t(w.task[row])*DispatchBytes(c),data,DispatchBytes(c),begin,end);
        if(ScaleBytes(c)) SegmentCopy(m.send,scales+uint64_t(w.task[row])*ScaleBytes(c),
            data+DispatchBytes(c),ScaleBytes(c),begin,end);
        const auto pad=data+DispatchBytes(c)+ScaleBytes(c);
        SegmentZero(m.send,pad,(row+1)*stride-pad,begin,end);
    }
}
HEP_FN void PrepareFanout(Config c,Memory m,Work w) {
    m.state->phase=DispatchExpand;BeginPack(c,m);
    if(m.state->error) return;
    for(uint64_t i=0;i<m.state->received;++i) w.head[i]=w.tail[i]=End;
    for(uint32_t peer=0;peer<c.world;++peer) {
        if(m.groups[peer]!=m.groups[c.rank]) continue;
        for(uint64_t i=0;i<m.state->received;++i) {
            auto* row=m.recv+i*Stride(c);
            if(Head(row)->primary!=c.rank) {m.state->error=BadRecord;return;}
            bool found=false;
            for(uint32_t k=0;k<c.topk;++k) if(Routes(row)[k].rank==int32_t(peer)) found=true;
            if(!found) continue;
            if(!Reserve(c,m,peer)) return;
            const uint32_t out=uint32_t(m.state->packed++);
            w.task[out]=i;w.next[out]=End;
            if(w.tail[i]==End) w.head[i]=out;
            else w.next[w.tail[i]]=out;
            w.tail[i]=out;
        }
    }
}
HEP_FN void CopyFanout(Config c,Memory m,Work w,uint32_t core,uint32_t cores) {
    if(m.state->error) return;
    const auto stride=Stride(c),bytes=m.state->packed*stride;
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/stride;row<m.state->packed&&row*stride<end;++row)
        SegmentCopy(m.send,m.recv+uint64_t(w.task[row])*stride,row*stride,stride,begin,end);
}
HEP_FN void PrepareExperts(Config c,Memory m,Work w,HEP_GM int32_t* ids,HEP_GM uint64_t* valid,bool hasScale) {
    m.state->experts=0;*valid=0;
    if(ScaleBytes(c)&&!hasScale) m.state->error=BadRoute;
    if(m.state->error) return;
    for(uint64_t i=0;i<m.state->received;++i) {
        auto* row=m.recv+i*Stride(c);const auto h=Read(Head(row));
        if(h.source>=c.world||h.token>=c.tokens||h.primary>=c.world) {m.state->error=BadRecord;return;}
        for(uint32_t k=0;k<c.topk;++k) {
            const auto route=Read(Routes(row)+k);
            if(route.rank!=int32_t(c.rank)) continue;
            if(m.state->experts>=c.capacity) {m.state->error=Capacity;return;}
            const auto out=m.state->experts++;
            Store(m.mapping+out,Mapping{h.source,h.token,k,h.primary,route.expert,route.weight});
            ids[out]=route.expert;w.task[out]=i;
        }
    }
    *valid=m.state->experts;
}
HEP_FN void CopyExpertPart(Config c,Memory m,Work w,HEP_GM uint8_t* output,
    uint64_t width,uint64_t sourceOffset,uint32_t core,uint32_t cores) {
    if(m.state->error||!width) return;
    const auto bytes=m.state->experts*width;
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/width;row<m.state->experts&&row*width<end;++row)
        SegmentCopy(output,DispatchData(m.recv+uint64_t(w.task[row])*Stride(c),c)+sourceOffset,
            row*width,width,begin,end);
}
HEP_FN uint32_t AddGroup(Config c,Memory m,Work& w,Header h,uint32_t input) {
    if(h.source>=c.world||h.token>=c.tokens||h.primary>=c.world) {m.state->error=BadRecord;return 0;}
    auto key=uint64_t(h.source)*c.tokens+h.token;
    if(!m.index[key]) {
        if(w.used>=c.capacity) {m.state->error=Capacity;return 0;}
        const uint32_t g=w.used++;
        m.index[key]=g+1;w.head[g]=w.tail[g]=End;
        Store(Head(m.accum+uint64_t(g)*AccumStride(c)),h);
    }
    const uint32_t g=m.index[key]-1;
    w.next[input]=End;
    if(w.tail[g]==End) w.head[g]=input;
    else w.next[w.tail[g]]=input;
    w.tail[g]=input;
    return g;
}
HEP_FN void PrepareReduction(Config c,Memory m,Work w,bool toSource) {
    m.state->phase=toSource?CombineReturn:CombinePrimary;
    BeginPack(c,m);ResetIndex(c,m);w.used=0;
    if(m.state->error) return;
    const uint64_t size=toSource?m.state->received:m.state->experts;
    for(uint32_t i=0;i<size;++i) {
        Header h{};
        if(toSource) {
            h=Read(Head(m.recv+uint64_t(i)*CombineStride(c)));
            if(h.primary!=c.rank) {m.state->error=BadRecord;return;}
        } else {
            const auto map=Read(m.mapping+i);h=Header{map.source,map.token,map.primary,0};
        }
        AddGroup(c,m,w,h,i);
        if(m.state->error) return;
    }
    for(uint32_t peer=0;peer<c.world;++peer) for(uint32_t g=0;g<w.used;++g) {
        const auto h=Read(Head(m.accum+uint64_t(g)*AccumStride(c)));
        if((toSource?h.source:h.primary)!=peer) continue;
        if(!Reserve(c,m,peer)) return;
        const auto out=m.state->packed++;
        w.task[out]=g;Store(Head(m.send+out*CombineStride(c)),h);
    }
}
HEP_FN void ReduceWire(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    bool weighted,bool toSource,uint32_t core,uint32_t cores) {
    if(m.state->error) return;
    const auto stride=CombineStride(c),bytes=m.state->packed*stride;
    const uint64_t element=TypeBytes(c.combineType);
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/stride;row<m.state->packed&&row*stride<end;++row) {
        const auto data=row*stride+sizeof(Header);
        const auto lo=Max(begin,data),hi=Min(end,data+uint64_t(c.width)*element);
        for(uint64_t at=lo;at<hi;at+=element) {
            const auto col=(at-data)/element;float sum=0;
            for(uint32_t i=w.head[w.task[row]];i!=End;i=w.next[i]) {
                if(toSource) sum+=LoadNumber(m.recv+uint64_t(i)*stride+sizeof(Header),col,c.combineType);
                else {
                    const float weight=weighted?1.0F:m.mapping[i].weight;
                    sum+=LoadNumber(input,uint64_t(i)*c.width+col,c.combineType)*weight;
                }
            }
            StoreNumber(m.send,at/element,c.combineType,sum);
        }
        const auto pad=data+uint64_t(c.width)*element;
        SegmentZero(m.send,pad,(row+1)*stride-pad,begin,end);
    }
}
HEP_FN void PrepareFinal(Config c,Memory m,Work w) {
    if(m.state->error) return;
    if(c.capacity<c.tokens) {m.state->error=Capacity;return;}
    for(uint32_t t=0;t<c.tokens;++t) w.head[t]=w.tail[t]=End;
    for(uint32_t i=0;i<m.state->received;++i) {
        const auto h=Read(Head(m.recv+uint64_t(i)*CombineStride(c)));
        if(h.source!=c.rank||h.token>=c.tokens) {m.state->error=BadRecord;return;}
        w.next[i]=End;
        if(w.tail[h.token]==End) w.head[h.token]=i;
        else w.next[w.tail[h.token]]=i;
        w.tail[h.token]=i;
    }
}
HEP_FN void ReduceFinal(Config c,Memory m,Work w,HEP_GM uint8_t* output,uint32_t core,uint32_t cores) {
    const uint64_t element=TypeBytes(c.combineType),bytes=uint64_t(c.tokens)*c.width*element;
    const auto begin=WorkBegin(bytes,core,cores)/element,end=WorkBegin(bytes,core+1,cores)/element;
    for(uint64_t at=begin;at<end;++at) {
        float sum=0;
        if(!m.state->error) for(uint32_t i=w.head[at/c.width];i!=End;i=w.next[i])
            sum+=LoadNumber(m.recv+uint64_t(i)*CombineStride(c)+sizeof(Header),at%c.width,c.combineType);
        StoreNumber(output,at,c.combineType,sum);
    }
}
HEP_FN void RestoreCounts(Config c,Memory m,HEP_GM const uint64_t* cached,uint64_t cachedEpoch=0,uint64_t expectedEpoch=0) {
    if(cachedEpoch!=expectedEpoch) m.state->error=BadRecord;
    const uint32_t pitch=CountPitch(c);
    for(uint32_t s=0;s<c.world;++s) {
        for(uint32_t d=0;d<c.world;++d) m.matrix[uint64_t(s)*pitch+d]=cached[uint64_t(d)*pitch+s];
        for(uint32_t d=c.world;d<pitch;++d) m.matrix[uint64_t(s)*pitch+d]=0;
    }
    // Validate actual row multiplicities; a changed route or stale mapping is
    // an error, never an excuse to send using an obsolete receive offset.
    if(!m.state->error) for(uint32_t p=0;p<c.world;++p)
        if(m.counts[p]!=m.matrix[uint64_t(c.rank)*pitch+p]) {m.state->error=BadRecord;break;}
}
} // namespace hep
