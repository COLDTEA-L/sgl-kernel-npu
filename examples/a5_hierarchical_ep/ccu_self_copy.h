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
    ccu::Variable cfg0,cfg1,parallel,offset,slice,chunkBytes,completedChunks;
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
                   std::array<ccu::Variable,4> go) {
        slice=hep::SelfSlice;offset=hep::SelfOffsetParam;chunkBytes=hep::SelfChunkBytes;
        // CANN 9.3 can construct SUB but reject it during GetInstrCount
        // (Unsupported repType[11]), even when chunks is zero at execution.
        // Count upwards with ADD; do not decrement the shared XN command.
        completedChunks=0;
        BuildStage("self_chunk_while");
        CCU_WHILE(completedChunks != chunks) {
            Set(0,src,dst,slice);
            cfg0=hep::SelfLoopParam(hep::SelfBatch,hep::SelfMaxIterations);
            parallel=hep::SelfParallelParam(hep::SelfLanes-1,0,1);
            BuildStage("self_chunk_group");
            {ccu::LoopGroup group(parallel,offset,1,{first});}
            src.addr+=chunkBytes;dst.addr+=chunkBytes;completedChunks+=1;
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
