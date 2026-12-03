#include "transport_plan.h"
#include <vector>
#include <stdexcept>
#include <cstdio>
void Require(bool ok) {if(!ok) throw std::runtime_error("native transport contract");}
int main() {
    for(uint32_t world:{2U,8U,16U,32U,64U,128U}) {
        hep::Config c{0,world,8,5120,6,100000,1,world*world+2*world};
        const auto pitch=hep::CountPitch(c);
        std::vector<int64_t> input(world*world);
        for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d)
            input[s*world+d]=s%3==0?0:(s+3*d)%7;
        std::vector<uint64_t> matrix(world*pitch),offsets(2*world);
        hep::State state{};hep::Memory m{};m.matrix=matrix.data();m.offsets=offsets.data();m.state=&state;
        for(bool transpose:{false,true}) for(uint32_t rank=0;rank<world;++rank) {
            c.rank=rank;state={};uint64_t sent=0,recv=0;
            for(uint32_t p=0;p<world;++p) {
                sent+=input[transpose?p*world+rank:rank*world+p];
                recv+=input[transpose?rank*world+p:p*world+rank];
            }
            hep::LoadTransportMatrix(c,m,input.data(),transpose,sent,recv);
            hep::PreparePlan(c,m);Require(!state.error&&state.received==recv&&state.packed==sent);
            uint64_t so=0,ro=0;
            for(uint32_t p=0;p<world;++p) {
                Require(offsets[p]==so&&offsets[world+p]==ro);
                so+=input[transpose?p*world+rank:rank*world+p];
                ro+=input[transpose?rank*world+p:p*world+rank];
            }
            hep::LoadTransportMatrix(c,m,input.data(),transpose,sent+1,recv);Require(state.error==hep::BadRecord);
        }
        state={};input[0]=-1;hep::LoadTransportMatrix(c,m,input.data(),false,0,0);Require(state.error);
        state={};input[0]=c.capacity+1;hep::LoadTransportMatrix(c,m,input.data(),false,0,0);Require(state.error);
        for(auto& n:input)n=0;
        state={};hep::LoadTransportMatrix(c,m,input.data(),false,0,0);hep::PreparePlan(c,m);Require(!state.error);
    }
    std::puts("NATIVE_TRANSPORT_PLAN_PASS EP2/8/16/32/64/128 transpose ragged zero invalid");
}
