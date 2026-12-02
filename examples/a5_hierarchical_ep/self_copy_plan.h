#pragma once
#include "core.h"
namespace hep {
// Same 8 x 32KiB geometry and bit packing as the hardware-tested EP8
// grouped_local_copy_kernel (430ff0). Chunking avoids the loop-count limit.
constexpr uint64_t SelfSlice=32768,SelfLanes=8,SelfBatch=SelfSlice*SelfLanes;
constexpr uint64_t SelfMaxIterations=8191,SelfChunkBytes=SelfBatch*SelfMaxIterations;
HEP_FN uint64_t SelfLoopParam(uint64_t step,uint64_t iterations) {
    return ((step&0x1ffffffffULL)<<13)|(iterations&0x3fffULL);
}
HEP_FN uint64_t SelfParallelParam(uint64_t repeat,uint64_t index,uint64_t total) {
    return ((repeat&0xffULL)<<55)|((index&0xffULL)<<48)|((total&0xffULL)<<41);
}
constexpr uint64_t SelfOffsetParam=(SelfSlice<<21)|((SelfSlice/4096)<<10)|1ULL;
struct SelfCopyCommand {uint64_t chunks,go[4];};
HEP_FN SelfCopyCommand SelfCopyPlan(uint64_t bytes) {
    SelfCopyCommand c{};
    c.chunks=bytes/SelfChunkBytes;bytes%=SelfChunkBytes;
    const auto m=bytes/SelfBatch,n=(bytes%SelfBatch)/SelfSlice,p=bytes%SelfSlice;
    c.go[0]=m*SelfBatch;c.go[1]=m;
    if(n&&!p) {c.go[2]=SelfParallelParam(n-1,0,1);c.go[3]=SelfSlice;}
    else if(!n&&p) {c.go[2]=SelfParallelParam(0,0,1);c.go[3]=p;}
    else if(n&&p) {c.go[2]=SelfParallelParam(n-1,1,2);c.go[3]=p;}
    return c;
}
}
