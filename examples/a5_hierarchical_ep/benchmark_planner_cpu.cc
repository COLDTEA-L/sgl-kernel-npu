// CPU algorithm cost only. EP8 matrices are the supplied step0/40; EP32 is
// four replicated node-local matrices plus one record per cross-node edge,
// NOT a captured EP32 workload. No payload storage is accessed by this bench.
#define main hep_reference_main
#include "test_core.cc"
#undef main
#include "fast_plan_topology.h"
#include <chrono>
#include <array>
const uint32_t matrices[2][64]={
{4,5,1,8,2,6,8,2,818,696,757,672,556,792,697,520,4,2,4,5,5,4,9,3,4,7,4,6,3,2,6,4,4,4,4,10,2,5,6,1,6,3,2,3,3,8,9,2,5,4,0,4,1,11,9,2,4,2,3,5,2,4,13,3},
{5704,2001,3328,3394,2496,2465,2640,2164,3938,1717,3248,3290,2559,2811,3633,2996,3844,1583,4134,3545,2681,2604,2882,2919,3724,1738,3890,4006,2533,2648,2911,2742,2812,1785,2984,3676,3326,3371,3514,2724,3588,1660,3572,4366,2535,2911,3394,2166,4281,1803,2829,3635,2871,2695,3178,2900,3808,1737,3747,3561,2658,2761,2869,3051}
};
int main(){
 volatile uint64_t sink=0;
 for(uint32_t world:{8U,32U}) for(unsigned step=0;step<2;++step) for(uint64_t stride:std::array<uint64_t,2>{5312,10240}) {
  Rank r(1,world,8,8,7);r.c.capacity=100000;r.c.matrixRecordBytes=stride;r.state.phase=hep::DispatchExpand;
  for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d)
   r.matrix[s*hep::CountPitch(r.c)+d]=s/8==d/8?matrices[step][(s%8)*8+d%8]:1;
  auto compact=hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data()),reference=compact;reference.enabled=0;
  auto wide=compact;wide.narrow=0;
  hep::FastWork work{};hep::PlanStats stats{};
  std::array<double,4> times{};std::array<uint64_t,4> after{},alternate{};
  for(unsigned mode=0;mode<4;++mode){
   std::array<double,7> batches{};
   for(unsigned batch=0;batch<7;++batch){
    const auto start=std::chrono::steady_clock::now();
    for(unsigned it=0;it<1000;++it){
     r.state.relayBytes=r.state.relayFlows=0;
     hep::PlanConfigured(r.c,r.mem(),mode!=0,mode==1?&reference:mode==3?&wide:&compact,&work,&stats);sink=sink+stats.after;
    }
    batches[batch]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/1000;
   }
   std::sort(batches.begin(),batches.end());times[mode]=batches[3];after[mode]=stats.after;alternate[mode]=r.state.relayBytes;
  }
  Check(after[2]==after[3] && alternate[2]==alternate[3],"register32 vs compact64 benchmark plan");
  std::printf("CPU_PLANNER world=%u step=%u stride=%lu A_us=%.3f ref_B_us=%.3f compact_B_us=%.3f ref_inc=%.3f compact_inc=%.3f after_ref=%lu after_compact=%lu own_alt_ref=%lu own_alt_compact=%lu compact64_B_us=%.3f compact64_inc=%.3f\n",world,step?40:0,stride,times[0],times[1],times[2],times[1]-times[0],times[2]-times[0],after[1],after[2],alternate[1],alternate[2],times[3],times[3]-times[0]);
 }
 std::printf("CPU_ONLY no_AIV_timing checksum=%lu\n",uint64_t(sink));
}
