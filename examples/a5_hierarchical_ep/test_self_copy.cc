#include "self_copy_plan.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

void Check(bool ok) {if(!ok) throw std::runtime_error("self copy group coverage/encoding");}
void Case(uint64_t bytes) {
    try {
    const auto c=hep::SelfCopyPlan(bytes);
    uint64_t covered=c.chunks*hep::SelfChunkBytes;
    Check(covered<=bytes&&c.go[1]<hep::SelfMaxIterations);
    Check(c.go[0]==c.go[1]*hep::SelfBatch);
    covered+=c.go[0];
    if(c.go[2]) {
        const auto repeat=(c.go[2]>>55)&255,index=(c.go[2]>>48)&127,total=(c.go[2]>>41)&127;
        Check(repeat<8&&index<total&&(total==1||total==2));
        Check(c.go[3]>0&&c.go[3]<=hep::SelfSlice);
        // Decode the public group config independently: single template means
        // repeat+1 equal slices; two templates mean a residual plus full slices.
        covered+=total==1?(repeat+1)*c.go[3]:c.go[3]+(repeat+1)*hep::SelfSlice;
    } else Check(c.go[3]==0);
    Check(covered==bytes);
    auto cfg=hep::SelfLoopParam(hep::SelfBatch,hep::SelfMaxIterations);
    Check((cfg&0x3fff)==hep::SelfMaxIterations&&(cfg>>13)==hep::SelfBatch);
} catch(...) {std::fprintf(stderr,"self bytes=%lu\n",bytes);throw;}
}
int main() {
    try {
        for(uint64_t x=0;x<2*hep::SelfBatch;x+=64) Case(x);
        for(uint64_t edge:{hep::SelfSlice,hep::SelfBatch,hep::SelfChunkBytes,2*hep::SelfChunkBytes})
            for(uint64_t delta:{0ULL,64ULL,5312ULL,10240ULL}) {Case(edge+delta);if(edge>=delta) Case(edge-delta);}
        // Registration emits every branch, including >2GiB chunks for tiny
        // inputs. Model the ADD-only traversal and verify the command survives
        // unchanged for the next use; the ABI check separately rejects SUB.
        for(uint64_t bytes:std::array<uint64_t,5>{0,hep::SelfChunkBytes-64,hep::SelfChunkBytes,
                hep::SelfChunkBytes+64,3*hep::SelfChunkBytes+hep::SelfBatch+64}) {
            const auto command=hep::SelfCopyPlan(bytes);
            uint64_t completed=0,source=4096,destination=8192;
            while(completed!=command.chunks) {
                source+=hep::SelfChunkBytes;destination+=hep::SelfChunkBytes;completed+=1;
            }
            Check(source-4096==bytes-bytes%hep::SelfChunkBytes);
            Check(destination-8192==source-4096);
            Check(command.chunks==bytes/hep::SelfChunkBytes);
        }
        Case((~uint64_t{0})/64*64);
        uint64_t seed=42;
        for(uint32_t i=0;i<10000;++i) {seed=seed*6364136223846793005ULL+1;Case((seed% (8*hep::SelfChunkBytes))/64*64);}
        std::puts("SELF_COPY_PLAN_PASS zero/tails/batches/multi_chunk (CPU encoding, not CCU execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"SELF_COPY_PLAN_FAIL %s\n",e.what());return 1;}
}
