#pragma once
#include "payload_schedule.h"

// Payload UB uses [0,32768) and [65536,131136); planner [32768,65536) stays reserved. These engines are
// phase-scoped and must Drain before a barrier, planner entry or UB reuse.
namespace hep {
namespace payload {
using namespace AscendC;
constexpr uint32_t InputBytes=PayloadTileElements*4;
constexpr uint32_t TmpOffset=65536,AccumOffset=TmpOffset+InputBytes;
constexpr uint32_t OutputOffset=AccumOffset+2*InputBytes;
constexpr uint32_t ZeroOffset=OutputOffset+4*PayloadTileElements;
static_assert(2*InputBytes<=32768&&ZeroOffset+64<=192*1024,"payload/planner UB partition");
template<class T> HEP_FN LocalTensor<T> UB(uint32_t off,uint32_t n) {
    return LocalTensor<T>(TPosition::VECCALC,off,n);
}
HEP_FN TEventID Event(uint32_t bank) {return bank?EVENT_ID1:EVENT_ID0;}
template<class T> HEP_FN void Load(LocalTensor<T> ub,HEP_GM const uint8_t* src,uint32_t n) {
    AscendC::GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<HEP_GM T*>(const_cast<HEP_GM uint8_t*>(src)),n);
    DataCopyExtParams cp{1,n*uint32_t(sizeof(T)),0,0,0};
    DataCopyPadExtParams<T> pad{false,0,0,0};
    DataCopyPad(ub,gm,cp,pad);
}
template<class T> HEP_FN void StoreData(HEP_GM uint8_t* dst,LocalTensor<T> ub,uint32_t n) {
    AscendC::GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<HEP_GM T*>(dst),n);
    DataCopyExtParams cp{1,n*uint32_t(sizeof(T)),0,0,0};
    DataCopyPad(gm,ub,cp);
}
struct Padding {
    HEP_FN void Init() {
        Duplicate(UB<uint32_t>(ZeroOffset,16),uint32_t(0),16);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
    }
    HEP_FN void Zero(HEP_GM uint8_t* dst,uint32_t n) {
        StoreData(dst,UB<uint8_t>(ZeroOffset,64),n);
    }
    HEP_FN void Drain() {
        SetFlag<HardEvent::MTE3_S>(EVENT_ID4);WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
    }
};
struct CopyEngine : Padding {
    uint32_t cursor=0,length[2]{0,0};
    uint64_t source[2]{0,0};
    HEP_FN CopyEngine() {
        Init();
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    HEP_FN void Copy(HEP_GM uint8_t* dst,HEP_GM const uint8_t* src,uint32_t n) {
        // Two-entry source cache: repeated expert slots can reuse a UB row.
        // Partial tiles match only when both address AND byte count match.
        uint32_t b=cursor;
        for(uint32_t j=0;j<2;++j) if(source[j]==uint64_t(src)&&length[j]==n) b=j;
        const auto ev=Event(b);auto ub=UB<uint8_t>(b*PayloadCopyBytes,PayloadCopyBytes);
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        if(source[b]!=uint64_t(src)||length[b]!=n) {
            Load(ub,src,n);
            SetFlag<HardEvent::MTE2_MTE3>(ev);WaitFlag<HardEvent::MTE2_MTE3>(ev);
            source[b]=uint64_t(src);length[b]=n;
        }
        StoreData(dst,ub,n);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
        cursor=1-b;
    }
    HEP_FN void Drain() {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Padding::Drain();PipeBarrier<PIPE_ALL>();
    }
};

struct ReduceEngine : Padding {
    // Two input banks, tmp, two FP32 accumulators and BF16 output banks.
    // Planner's UB reservation is skipped. Independent banks allow next-tile
    // vector work to run while the previous tile's MTE3 store is pending.
    uint32_t n=0,type=0,outBank=1,inBank=0,pendingBank=0;
    float pendingWeight=1;
    bool pending=false,pendingMultiply=false;
    HEP_FN ReduceEngine() {
        Init();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
    HEP_FN LocalTensor<float> Acc() {return UB<float>(AccumOffset+outBank*InputBytes,PayloadTileElements);}
    HEP_FN TEventID OutEvent() {return outBank?EVENT_ID3:EVENT_ID2;}
    HEP_FN void Begin(uint32_t count,uint32_t dtype) {
        n=count;type=dtype;outBank^=1;
        WaitFlag<HardEvent::MTE3_V>(OutEvent());
        Duplicate(Acc(),0.0F,n);PipeBarrier<PIPE_V>();
    }
    HEP_FN void Consume() {
        if(!pending) return;
        const auto ev=Event(pendingBank);
        WaitFlag<HardEvent::MTE2_V>(ev);
        auto tmp=UB<float>(TmpOffset,PayloadTileElements);
        auto values=UB<float>(pendingBank*InputBytes,PayloadTileElements);
        if(type==Bf16) {
            Cast(tmp,UB<bfloat16_t>(pendingBank*InputBytes,PayloadTileElements),AscendC::RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();values=tmp;
        }
        // Keep multiplication and addition separate, in contributor order.
        // Wire/final reductions do not multiply; preweighted input uses 1.
        if(pendingMultiply) {
            Muls(tmp,values,pendingWeight,n);PipeBarrier<PIPE_V>();values=tmp;
        }
        AscendC::Add(Acc(),Acc(),values,n);PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(ev);pending=false;
    }
    HEP_FN void Add(HEP_GM const uint8_t* src,float weight,bool multiply) {
        // Start loading the NEXT contributor before consuming the pending one.
        const uint32_t b=inBank;const auto ev=Event(b);
        WaitFlag<HardEvent::V_MTE2>(ev);
        if(type==Bf16) Load(UB<bfloat16_t>(b*InputBytes,PayloadTileElements),src,n);
        else Load(UB<float>(b*InputBytes,PayloadTileElements),src,n);
        SetFlag<HardEvent::MTE2_V>(ev);
        Consume();
        pending=true;pendingBank=b;pendingWeight=weight;pendingMultiply=multiply;inBank^=1;
    }
    HEP_FN void End(HEP_GM uint8_t* dst) {
        Consume();
        const auto ev=OutEvent();
        if(type==Bf16) {
            auto output=UB<bfloat16_t>(OutputOffset+outBank*PayloadTileElements*2,PayloadTileElements);
            Cast(output,Acc(),AscendC::RoundMode::CAST_RINT,n);
            SetFlag<HardEvent::V_MTE3>(ev);WaitFlag<HardEvent::V_MTE3>(ev);
            StoreData(dst,output,n);
        } else {
            SetFlag<HardEvent::V_MTE3>(ev);WaitFlag<HardEvent::V_MTE3>(ev);
            StoreData(dst,Acc(),n);
        }
        SetFlag<HardEvent::MTE3_V>(ev);
    }
    HEP_FN void Drain() {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        Padding::Drain();PipeBarrier<PIPE_ALL>();
    }
};
} // namespace payload
HEP_FN void PipelineCopyDispatch(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    HEP_GM const uint8_t* scales,uint32_t core,uint32_t cores) {
    payload::CopyEngine e;ScheduleDispatch(c,m,w,input,scales,core,cores,e);e.Drain();
}
HEP_FN void PipelineCopyFanout(Config c,Memory m,Work w,uint32_t core,uint32_t cores) {
    payload::CopyEngine e;ScheduleFanout(c,m,w,core,cores,e);e.Drain();
}
HEP_FN void PipelineCopyExpertPart(Config c,Memory m,Work w,HEP_GM uint8_t* output,
    uint64_t width,uint64_t offset,uint32_t core,uint32_t cores) {
    payload::CopyEngine e;ScheduleExperts(c,m,w,output,width,offset,core,cores,e);e.Drain();
}
HEP_FN void PipelineReduceWire(Config c,Memory m,Work w,HEP_GM const uint8_t* input,
    bool weighted,bool wire,uint32_t core,uint32_t cores) {
    payload::ReduceEngine e;ScheduleReduceWire(c,m,w,input,weighted,wire,core,cores,e);e.Drain();
}
HEP_FN void PipelineReduceFinal(Config c,Memory m,Work w,HEP_GM uint8_t* output,uint32_t core,uint32_t cores) {
    payload::ReduceEngine e;ScheduleReduceFinal(c,m,w,output,core,cores,e);e.Drain();
}
} // namespace hep
