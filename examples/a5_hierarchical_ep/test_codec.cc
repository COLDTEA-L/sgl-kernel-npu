#include "core.h"
extern "C" void encode_bf16(const float* input,uint16_t* output,uint64_t count) {
    for(uint64_t i=0;i<count;++i) output[i]=hep::ToBf16(input[i]);
}
