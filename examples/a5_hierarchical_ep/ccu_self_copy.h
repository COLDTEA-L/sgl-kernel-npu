#pragma once
#include "self_copy_plan.h"
// Included by runtime.cc after the public CCU headers and EMIT definition.
// Remote writes have already been issued when this routine runs. Each group
// joins on-device; the operator Done is published only after local AND remote
// completion. Resources are allocated once and reused across both phases.
class CcuSelfCopy {
    static uint32_t Allocation(const char* stage,uint32_t count) {
        BuildStage(stage);return count;
    }
    ccu::Array<ccu::CcuBuffer> buffers{Allocation("self_ms_alloc",64)};
    ccu::Array<ccu::Event> events{Allocation("self_events_alloc",8)};
    std::array<ccu::LocalAddr,2> bodySrc,bodyDst;
    std::array<ccu::Variable,2> bodyBytes;
    ccu::Variable cfg0,cfg1,parallel,offset,slice,chunkBytes,chunkActive;
    ccu::Func MakeBody(size_t i) {
        BuildStage("self_loop_func");
        return ccu::Func([this,i]() {
            BuildStage("self_loop_localcopy_in");
            CCU_THROW_IF_FAILED(ccu::LocalCopy(buffers[i*8],bodySrc[i],bodyBytes[i],events[i]),"self HBM to MS");
            BuildStage("self_loop_read_wait");
            CCU_THROW_IF_FAILED(ccu::EventWait(events[i]),"self read completion");
            BuildStage("self_loop_localcopy_out");
            CCU_THROW_IF_FAILED(ccu::LocalCopy(bodyDst[i],buffers[i*8],bodyBytes[i],events[i]),"self MS to HBM");
            BuildStage("self_loop_write_wait");
            CCU_THROW_IF_FAILED(ccu::EventWait(events[i]),"self write completion");
        });
    }
    ccu::Func body0=MakeBody(0),body1=MakeBody(1);
    ccu::Loop first{cfg0,body0},repeat{cfg1,body1};
    void Set(size_t i,ccu::LocalAddr src,ccu::LocalAddr dst,ccu::Variable len) {
        bodySrc[i].addr=src.addr;bodySrc[i].token=src.token;
        bodyDst[i].addr=dst.addr;bodyDst[i].token=dst.token;bodyBytes[i]=len;
    }
public:
    CcuResult Emit(ccu::LocalAddr src,ccu::LocalAddr dst,ccu::Variable chunks,
                   std::array<ccu::Variable,4> go,uint64_t maxChunks) {
        slice=hep::SelfSlice;offset=hep::SelfOffsetParam;chunkBytes=hep::SelfChunkBytes;
        // A5's V1 translator rejects SUB and var-to-var conditional jumps.
        // Unroll on HOST using the allocated send-buffer bound. The only
        // runtime tests are EQ/NE with an immediate (no GT/GE, no back edge).
        // Once i reaches chunks, latch off every remaining unrolled block.
        // For ordinary (<~2GiB) arenas this emits no chunk branch at all.
        if(maxChunks) chunkActive=1;
        for(uint64_t i=0;i<maxChunks;++i) {
            BuildStage("self_chunk_immediate_guard");
            CCU_IF(chunks == i) {chunkActive=0;}
            CCU_IF(chunkActive != 0) {
                Set(0,src,dst,slice);
                cfg0=hep::SelfLoopParam(hep::SelfBatch,hep::SelfMaxIterations);
                parallel=hep::SelfParallelParam(hep::SelfLanes-1,0,1);
                BuildStage("self_chunk_group");
                {ccu::LoopGroup group(parallel,offset,1,{first});}
                src.addr+=chunkBytes;dst.addr+=chunkBytes;
            }
        }
        BuildStage("self_bulk_if");
        CCU_IF(go[0] != 0) {
            Set(0,src,dst,slice);
            cfg0=hep::SelfLoopParam(hep::SelfBatch,0);cfg0+=go[1];
            parallel=hep::SelfParallelParam(hep::SelfLanes-1,0,1);
            BuildStage("self_bulk_group");
            ccu::LoopGroup group(parallel,offset,1,{first});
        }
        BuildStage("self_tail_if");
        CCU_IF(go[2] != 0) {
            src.addr+=go[0];dst.addr+=go[0];Set(0,src,dst,go[3]);
            src.addr+=go[3];dst.addr+=go[3];Set(1,src,dst,slice);
            cfg0=hep::SelfLoopParam(0,1);cfg1=hep::SelfLoopParam(0,1);
            BuildStage("self_tail_group");
            ccu::LoopGroup group(go[2],offset,2,{first,repeat});
        }
        return CcuResult::CCU_SUCCESS;
    }
};
