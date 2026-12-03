// Model legal out-of-order completion of bypass stores inside one phase.
// This is not an NPU emulator: no device execution/cache correctness claim.
#include <cstdint>
#include <cstring>
#include <vector>
#include <set>
#include <stdexcept>
#include <cstdio>
namespace {
struct PendingWord {uint8_t* address;uint32_t value;};
std::vector<PendingWord> pending;
template<class T> void QueueMetaPut(T* destination,const T& value) {
    static_assert(sizeof(T)%4==0,"same word stores as device MetaPut");
    for(uint32_t i=0;i<sizeof(T);i+=4) {
        uint32_t word;std::memcpy(&word,reinterpret_cast<const uint8_t*>(&value)+i,4);
        pending.push_back({reinterpret_cast<uint8_t*>(destination)+i,word});
    }
}
bool CompleteReverse() {
    std::set<uint8_t*> addresses;bool unique=true;
    for(auto i=pending.rbegin();i!=pending.rend();++i) {
        unique=addresses.insert(i->address).second&&unique;
        std::memcpy(i->address,&i->value,4);
    }
    pending.clear();return unique;
}
}
#define HEP_TEST_META_PUT QueueMetaPut
#define main hep_scalar_reference_main
#include "test_core.cc"
#undef main
#include "indexed_plan.h"

int main() {
    try {
        // The former End -> real-index update can legally finish as End.
        uint32_t negative=0;
        QueueMetaPut(&negative,hep::End);QueueMetaPut(&negative,uint32_t(7));
        Check(!CompleteReverse()&&negative==hep::End,"WAW negative control");
        for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) for(uint32_t cores:{1U,2U,4U,8U,16U}) {
            Rank rank(0,8,8,0,65,dtype,hep::Bf16);
            auto c=rank.c;auto m=rank.mem();
            std::vector<uint8_t> arena(hep::IndexedLayout(c).bytes,0xa5);
            auto p=hep::IndexedMemory(c,reinterpret_cast<uint64_t>(arena.data()));
            std::vector<uint32_t> task(c.capacity,hep::End);
            hep::Work w{task.data(),nullptr,nullptr,nullptr,0};
            for(uint32_t epoch=0;epoch<12;++epoch) {
                const uint32_t received=17+epoch;
                m.state->received=received;m.state->error=0;
                for(uint32_t i=0;i<received;++i) {
                    auto* row=m.recv+uint64_t(i)*hep::Stride(c);
                    hep::Store(hep::Head(row),hep::Header{i%8,i%c.tokens,i%8,0});
                    for(uint32_t k=0;k<c.topk;++k)
                        hep::Store(hep::Routes(row)+k,hep::Route{
                            int32_t(k<(i+epoch)%(c.topk+1)?0:1),int32_t(k),float(k+1)/32});
                }
                for(uint32_t core=0;core<cores;++core) hep::CountExperts(c,m,p,true,core,cores);
                hep::PrefixMeta(c,m,p,cores,hep::DispatchExpand,true);
                for(uint32_t core=cores;core-->0;)
                    hep::EmitExperts(c,m,w,p,rank.ids.data(),core,cores);
                Check(CompleteReverse(),"more than one bypass write to a word before DSB");
                uint32_t out=0;
                for(uint32_t i=0;i<received;++i) {
                    const uint32_t count=(i+epoch)%(c.topk+1);
                    Check(p.primary.head[i]==(count?out:hep::End),"out-of-order head");
                    for(uint32_t k=0;k<count;++k,++out) {
                        Check(p.primary.next[out]==(k+1<count?out+1:hep::End),"out-of-order next");
                        Check(task[out]==i&&rank.ids[out]==int32_t(k),"expert identity");
                        Check(m.mapping[out].token==i%c.tokens&&m.mapping[out].weight==float(k+1)/32,"mapping data");
                    }
                }
                Check(out==m.state->experts,"expert count");
            }
        }
        std::puts("METADATA_STORE_ORDER_PASS single_write_per_word=1 reversed_completion=1 negative_control=1 (CPU model, no NPU execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"METADATA_STORE_ORDER_FAIL %s\n",e.what());return 1;}
}
