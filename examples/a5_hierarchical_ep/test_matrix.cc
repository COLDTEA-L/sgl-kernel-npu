#define main hep_reference_main
#include "test_core.cc"
#undef main

int main() {
    try {
        for(uint32_t world:{2U,8U,17U,32U}) for(uint64_t stride:{64ULL,320ULL,512ULL,5312ULL,10240ULL}) {
            std::vector<Rank> ranks;
            for(uint32_t r=0;r<world;++r) {
                ranks.emplace_back(r,world,8,world*3,uint32_t(stride/2),hep::Bf16,hep::Bf16);
                ranks.back().c.matrixRecordBytes=stride;
            }
            for(uint32_t iteration=0;iteration<8;++iteration) {
                for(auto& r:ranks) {
                    r.state={};r.state.phase=hep::DispatchExpand;
                    std::fill(r.counts.begin(),r.counts.end(),0);
                    std::fill(r.recv.begin(),r.recv.end(),0xa5);
                    uint64_t row=0;
                    for(uint32_t d=0;d<world;++d) {
                        // all-zero, zero senders that still receive, self, skew,
                        // changing counts on the same allocations and raw widths.
                        const uint32_t n=iteration==0?0:iteration==1?(r.c.rank==1?3:0):
                            iteration==2?(d==r.c.rank?2:0):(r.c.rank*3+d+iteration)%4;
                        r.counts[d]=n;
                        for(uint32_t i=0;i<n;++i,++row) for(uint64_t j=0;j<stride;++j)
                            r.send[row*stride+j]=uint8_t((r.c.rank*31+d*13+i*7+j+iteration)%251);
                    }
                    r.state.packed=row;
                }
                Exchange(ranks,iteration%2,iteration==7); // full planner, forced direct payload at epoch7
                for(uint32_t d=0;d<world;++d) {
                    auto& dst=ranks[d];Check(!dst.state.error,"raw matrix capacity");
                    uint64_t pos=0;
                    for(uint32_t s=0;s<world;++s) for(uint32_t i=0;i<ranks[s].counts[d];++i,++pos)
                        for(uint64_t j=0;j<stride;++j)
                            Check(dst.recv[pos*stride+j]==uint8_t((s*31+d*13+i*7+j+iteration)%251),"raw stride/all-byte receive mismatch");
                    Check(pos==dst.state.received,"raw matrix column count");
                }
            }
        }
        std::puts("MATRIX_CPU_PASS raw_width/counts/offsets/zero_rows/repeated_workloads/plan_only (no CCU execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"MATRIX_CPU_FAIL %s\n",e.what());return 1;}
}
