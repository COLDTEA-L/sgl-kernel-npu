// Run the shared tiled schedules against the independent scalar end-to-end
// MoE oracle. This validates addresses, tails, contributor ordering, scales,
// multi-rank grouping and core ownership; it does NOT emulate MTE events.
#include "payload_schedule.h"
#include <vector>
#include <cstring>
#include <stdexcept>
namespace hep {
struct CpuCopyEngine {
    void Copy(uint8_t* dst,const uint8_t* src,uint32_t n) {
        if(!n||n>PayloadCopyBytes) throw std::runtime_error("copy tile bound");
        std::memcpy(dst,src,n);
    }
    void Zero(uint8_t* dst,uint32_t n) {
        if(n>63) throw std::runtime_error("padding bound");
        std::memset(dst,0,n);
    }
};
struct CpuReduceEngine : CpuCopyEngine {
    std::vector<float> acc;uint32_t type=0;
    void Begin(uint32_t n,uint32_t dtype) {
        if(!n||n>PayloadTileElements) throw std::runtime_error("reduction tile bound");
        acc.assign(n,0);type=dtype;
    }
    void Add(const uint8_t* src,float weight,bool multiply) {
        for(uint32_t i=0;i<acc.size();++i) {
            float value=LoadNumber(src,i,type);
            if(multiply) value*=weight;
            acc[i]+=value;
        }
    }
    void End(uint8_t* dst) {
        for(uint32_t i=0;i<acc.size();++i) StoreNumber(dst,i,type,acc[i]);
    }
};
inline void PipelineCopyDispatch(Config c,Memory m,Work w,const uint8_t* input,const uint8_t* scales,uint32_t core,uint32_t cores) {
    CpuCopyEngine e;ScheduleDispatch(c,m,w,input,scales,core,cores,e);
}
inline void PipelineCopyFanout(Config c,Memory m,Work w,uint32_t core,uint32_t cores) {
    CpuCopyEngine e;ScheduleFanout(c,m,w,core,cores,e);
}
inline void PipelineCopyExpertPart(Config c,Memory m,Work w,uint8_t* output,uint64_t width,uint64_t offset,uint32_t core,uint32_t cores) {
    CpuCopyEngine e;ScheduleExperts(c,m,w,output,width,offset,core,cores,e);
}
inline void PipelineReduceWire(Config c,Memory m,Work w,const uint8_t* input,bool weighted,bool wire,uint32_t core,uint32_t cores) {
    CpuReduceEngine e;ScheduleReduceWire(c,m,w,input,weighted,wire,core,cores,e);
}
inline void PipelineReduceFinal(Config c,Memory m,Work w,uint8_t* output,uint32_t core,uint32_t cores) {
    CpuReduceEngine e;ScheduleReduceFinal(c,m,w,output,core,cores,e);
}
}
#define CopyDispatch PipelineCopyDispatch
#define CopyFanout PipelineCopyFanout
#define CopyExpertPart PipelineCopyExpertPart
#define ReduceWire PipelineReduceWire
#define ReduceFinal PipelineReduceFinal
#define HEP_PARALLEL_NO_MAIN
#ifdef HEP_TEST_INDEXED
#include "test_indexed_plan.cc"
#else
#include "test_parallel.cc"
#endif
int main() {
    try {
        CacheErrors();
#ifdef HEP_TEST_INDEXED
        SingleGroupCases();
#endif
        for(uint32_t cores:{1U,2U,4U,8U,16U}) for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) {
            ParallelCase(8,8,5120,dtype,cores,true);
            ParallelCase(8,4,65,dtype,cores,false);
            ParallelCase(32,8,129,dtype,cores,false);
        }
        for(uint32_t width:{1U,7U,31U,33U,1023U,1024U,1025U,4095U,4096U,4097U,8193U})
            ParallelCase(3,2,width,hep::Bf16,4,false,true);
        ParallelCase(16,8,64,hep::Fp8E4m3,8,false);
        ParallelCase(64,8,33,hep::Bf16,8,false);
        ParallelCase(128,8,33,hep::Bf16,8,false);
        for(uint32_t ep:{8U,32U,64U,128U}) for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3})
            ParallelCase(ep,8,65,dtype,4,false,true,true);
        for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3})
            ParallelCase(8,8,65,dtype,4,false,true,2);
        std::puts("RAGGED_MOE_CPU_PASS zero/nonuniform local inputs; common remote token index");
        std::puts("PAYLOAD_PIPELINE_CPU_PASS (schedule/numerics only; no device DMA or vector execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"PAYLOAD_PIPELINE_FAIL %s\n",e.what());return 1;}
}
