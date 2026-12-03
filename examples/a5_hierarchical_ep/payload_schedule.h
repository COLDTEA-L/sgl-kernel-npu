#pragma once
#include "parallel.h"
namespace hep {
// Shared by the device pipeline and CPU address/ordering oracle. Output owners
// retain the original 512-byte boundaries; DMA never rounds a GM write up.
constexpr uint32_t PayloadTileElements = 1024;
constexpr uint32_t PayloadCopyBytes = 8192;
template<class Engine>
HEP_FN void CopySlice(Engine& e, HEP_GM uint8_t* dst, HEP_GM const uint8_t* src,
                     uint64_t offset,uint64_t size,uint64_t begin,uint64_t end) {
    const auto a=Max(offset,begin),b=Min(offset+size,end);
    for(uint64_t at=a;at<b;) {
        const auto n=Min(b-at,PayloadCopyBytes);
        e.Copy(dst+at,src+at-offset,uint32_t(n));at+=n;
    }
}
template<class Engine>
HEP_FN void ZeroSlice(Engine& e,HEP_GM uint8_t* dst,uint64_t offset,uint64_t size,
                     uint64_t begin,uint64_t end) {
    const auto a=Max(offset,begin),b=Min(offset+size,end);
    if(a<b) e.Zero(dst+a,uint32_t(b-a)); // wire padding is at most 63 bytes
}
template<class Engine>
HEP_FN void ScheduleDispatch(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    HEP_GM const uint8_t* scales,uint32_t core,uint32_t cores,Engine& e) {
    if(m.state->error) return;
    const auto stride=Stride(c),bytes=m.state->packed*stride;
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/stride;row<m.state->packed&&row*stride<end;++row) {
        const auto data=row*stride+sizeof(Header)+uint64_t(c.topk)*sizeof(Route);
        CopySlice(e,m.send,input+uint64_t(w.task[row])*DispatchBytes(c),data,DispatchBytes(c),begin,end);
        if(ScaleBytes(c)) CopySlice(e,m.send,scales+uint64_t(w.task[row])*ScaleBytes(c),
            data+DispatchBytes(c),ScaleBytes(c),begin,end);
        const auto pad=data+DispatchBytes(c)+ScaleBytes(c);
        ZeroSlice(e,m.send,pad,(row+1)*stride-pad,begin,end);
    }
}
template<class Engine>
HEP_FN void ScheduleFanout(Config c,Memory m,Work w,uint32_t core,uint32_t cores,Engine& e) {
    if(m.state->error) return;
    const auto stride=Stride(c),bytes=m.state->packed*stride;
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    // Visit a source tile once, then its destinations. Each core keeps the
    // original disjoint 512-byte ownership, including boundary fragments.
    for(uint64_t src=0;src<m.state->received;++src) {
        if(w.head[src]==End) continue;
        for(uint64_t off=0;off<stride;off+=PayloadCopyBytes) {
            const auto n=Min(stride-off,PayloadCopyBytes);
            for(uint32_t row=w.head[src];row!=End;row=w.next[row])
                CopySlice(e,m.send,m.recv+src*stride+off,uint64_t(row)*stride+off,n,begin,end);
        }
    }
}
template<class Engine>
HEP_FN void ScheduleExperts(Config c,Memory m,Work w,HEP_GM uint8_t* output,
    uint64_t width,uint64_t sourceOffset,uint32_t core,uint32_t cores,Engine& e) {
    if(m.state->error||!width) return;
    const auto bytes=m.state->experts*width;
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/width;row<m.state->experts&&row*width<end;++row)
        CopySlice(e,output,DispatchData(m.recv+uint64_t(w.task[row])*Stride(c),c)+sourceOffset,
                  row*width,width,begin,end);
}
template<class Engine>
HEP_FN void ReduceSlice(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    bool weighted,bool wire,uint32_t head,uint64_t col,uint32_t n,HEP_GM uint8_t* dst,Engine& e) {
    e.Begin(n,c.combineType);
    for(uint32_t i=head;i!=End;i=w.next[i]) {
        const auto* src=wire?m.recv+uint64_t(i)*CombineStride(c)+sizeof(Header):
            input+uint64_t(i)*c.width*TypeBytes(c.combineType);
        const float weight=wire||weighted?1.0F:m.mapping[i].weight;
        e.Add(src+col*TypeBytes(c.combineType),weight,!wire);
    }
    e.End(dst);
}
template<class Engine>
HEP_FN void ScheduleReduceWire(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    bool weighted,bool toSource,uint32_t core,uint32_t cores,Engine& e) {
    if(m.state->error) return;
    const auto stride=CombineStride(c),bytes=m.state->packed*stride;
    const uint64_t element=TypeBytes(c.combineType);
    const auto begin=WorkBegin(bytes,core,cores),end=WorkBegin(bytes,core+1,cores);
    for(uint64_t row=begin/stride;row<m.state->packed&&row*stride<end;++row) {
        const auto data=row*stride+sizeof(Header),hi=Min(end,data+uint64_t(c.width)*element);
        for(uint64_t at=Max(begin,data);at<hi;) {
            const uint32_t n=uint32_t(Min((hi-at)/element,PayloadTileElements));
            ReduceSlice(c,m,w,input,weighted,toSource,w.head[w.task[row]],(at-data)/element,n,m.send+at,e);
            at+=uint64_t(n)*element;
        }
        const auto pad=data+uint64_t(c.width)*element;
        ZeroSlice(e,m.send,pad,(row+1)*stride-pad,begin,end);
    }
}
template<class Engine>
HEP_FN void ScheduleReduceFinal(Config c,Memory m,Work w,HEP_GM uint8_t* output,
    uint32_t core,uint32_t cores,Engine& e) {
    const uint64_t element=TypeBytes(c.combineType),bytes=uint64_t(c.tokens)*c.width*element;
    const auto begin=WorkBegin(bytes,core,cores)/element,end=WorkBegin(bytes,core+1,cores)/element;
    for(uint64_t at=begin;at<end;) {
        const uint32_t n=uint32_t(Min(Min(end-at,c.width-at%c.width),PayloadTileElements));
        const auto head=m.state->error?End:w.head[at/c.width];
        ReduceSlice(c,m,w,nullptr,false,true,head,at%c.width,n,output+at*element,e);
        at+=n;
    }
}
} // namespace hep
