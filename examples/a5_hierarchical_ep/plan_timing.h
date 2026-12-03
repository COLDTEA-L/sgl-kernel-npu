#pragma once
#include "core.h"
#ifndef HEP_PLAN_CLOCK
#define HEP_PLAN_CLOCK() uint64_t{0}
#endif
namespace hep {
// Raw SYS_CNT ticks; no assumed frequency. Opt-in diagnostic only.
struct PlanTiming {
    uint64_t begin,prepared,loaded,solved,endPlan,published,payloadDone,engine,phase;
};
HEP_FN uint64_t PlanClock() {return HEP_PLAN_CLOCK();}
}
