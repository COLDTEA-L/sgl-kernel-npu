#define main hep_reference_main
#include "test_core.cc"
#undef main
#include <chrono>

namespace {
uint64_t Reconstruct(Rank& r) {
    auto c=r.c;std::vector<uint64_t> load(c.resources,0);
    for(uint32_t s=0;s<c.world;++s) {
        load[c.world*c.world+2*s]=r.matrix[uint64_t(s)*hep::CountPitch(c)+c.world+1];
        load[c.world*c.world+2*s+1]=r.matrix[uint64_t(s)*hep::CountPitch(c)+c.world+2];
    }
    for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) {
        auto f=s*c.world+d;auto x=r.choices[f];
        const uint64_t bytes=r.matrix[uint64_t(s)*hep::CountPitch(c)+d]*hep::WireStride(c,r.state.phase);
        Check(x.directBytes+x.relayBytes==bytes,"global split coverage");
        Check(x.directBytes%64==0&&x.relayBytes%64==0,"global split alignment");
        if(s==d) {Check(!x.relayBytes,"self cannot relay");continue;}
        auto base=r.paths[f*c.maxPaths];
        load[base.resource0]+=x.directBytes;if(base.resource1!=base.resource0) load[base.resource1]+=x.directBytes;
        if(x.relayBytes) {
            Check(r.nodes[s]==r.nodes[d]&&r.nodes[s]==r.nodes[c.rank],"optional path must stay in planner node");
            Check(x.path>0&&x.path<c.maxPaths,"selected path index");
            const auto alt=r.paths[f*c.maxPaths+x.path];Check(alt.valid,"selected path must exist");
            load[alt.resource0]+=x.relayBytes;if(alt.resource1!=alt.resource0) load[alt.resource1]+=x.relayBytes;
        }
    }
    Check(load==r.loads,"whole-EP resource accounting");
    uint64_t peak=0;
    for(uint32_t s=0;s<c.world;++s) if(r.nodes[s]==r.nodes[c.rank]) {
        for(uint32_t d=0;d<c.world;++d) if(r.nodes[d]==r.nodes[c.rank])
            peak=std::max(peak,hep::Time(load[s*c.world+d],r.capacities[s*c.world+d]));
        for(uint32_t p=0;p<2;++p) {const auto id=c.world*c.world+2*s+p;peak=std::max(peak,hep::Time(load[id],r.capacities[id]));}
    }
    return peak;
}
void Verify(Rank& r,const hep::PlanStats& stats) {
    Check(!r.state.error,"global planner fixture capacity");
    Check(Reconstruct(r)==stats.after,"reported global peak");
    uint64_t moves=0;for(auto x:r.choices) moves+=x.relayBytes!=0;
    Check(moves==stats.moves,"global move accounting");
    Check((moves>0)==bool(stats.accepted),"partial candidate was published");
    Check(stats.after<=std::min(stats.before,stats.halfPeak),"must not worsen direct or half-split baseline");
    Check(stats.accepted?stats.after<stats.before:stats.after==stats.before,"strict global decrease or exact direct fallback");
}
void Hot(uint32_t world,uint32_t phase,bool bench) {
    Rank r(0,world,8,world*64*6,65,hep::Fp8E4m3,hep::Bf16);
    r.state.phase=phase;
    for(uint32_t n=0;n<world;n+=8) for(uint32_t p=n+1;p<n+8;++p) {
        uint32_t s=phase==hep::DispatchExpand?p:n,d=phase==hep::DispatchExpand?n:p;
        r.matrix[uint64_t(s)*hep::CountPitch(r.c)+d]=64;
    }
    hep::PlanStats stats{};hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
    const auto bytes=64*hep::WireStride(r.c,phase);
    Check(stats.before==bytes&&stats.after==bytes*7/8&&stats.moves==7,"joint hot optimum at EP8/16/32/64/128");
    // Ranks within a machine reconstruct the same plan; other machines may
    // choose independently. A rank never publishes a remote node's changes.
    for(uint32_t rank=0;rank<world;++rank) {
        r.c.rank=rank;hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(stats.after==bytes*7/8&&stats.moves==7,"same node objective on every rank");
        for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d) {
            auto f=s*world+d;const bool active=r.matrix[s*hep::CountPitch(r.c)+d]!=0;
            const auto expected=active&&r.nodes[s]==r.nodes[rank]?bytes/8:0;
            Check(r.choices[f].relayBytes==expected,"node-local deterministic replay");
        }
    }
    r.c.rank=0;
    std::printf("NODE_GLOBAL_HOT_PASS world=%u phase=%u before=%lu after=%lu moves=%lu reduction_pct=12.5\n",world,phase,stats.before,stats.after,stats.moves);
    if(bench) {
        std::vector<double> us;
        for(uint32_t i=0;i<30;++i) {
            const auto t=std::chrono::steady_clock::now();hep::Plan(r.c,r.mem(),true,&stats);
            const double dt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
            if(i>=5) us.push_back(dt);
        }
        std::sort(us.begin(),us.end());
        std::printf("GLOBAL_PLAN_CPU world=%u phase=%u p50_us=%.3f (node scope, not AIV latency)\n",world,phase,us[us.size()/2]);
    }
    // A remote bottleneck must NOT veto a local improvement. Its own node
    // must still account for it, including mandatory cross-node TX/RX load.
    if(world>8) {
        const uint32_t port=r.c.world*r.c.world+2*8+(phase==hep::DispatchExpand);
        const auto field=r.c.world+(phase==hep::DispatchExpand?2:1);
        r.matrix[8*hep::CountPitch(r.c)+field]=bytes/2;
        hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(stats.accepted&&stats.after==bytes*7/8,"unrelated remote background cannot veto local gain");
        r.c.rank=8;hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(stats.accepted&&stats.after==bytes*15/16,"own L1 background reduces node gain");
        r.matrix[8*hep::CountPitch(r.c)+field]=bytes*4;
        hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(!stats.accepted&&r.loads[port]==bytes*4,"own fixed bottleneck rolls back all local flows");
        r.c.rank=0;hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(stats.accepted&&stats.after==bytes*7/8,"other node's failed target must not cancel this node");
        r.matrix[8*hep::CountPitch(r.c)+field]=0;
        r.matrix[8]=256; // 0 -> 8 mandatory cross-node L1 traffic.
        hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(!stats.accepted,"fixed cross-node TX bottleneck cannot be hidden");
        Check(r.loads[world*world]==bytes*4&&r.loads[world*world+17]>=bytes*4,"cross-node TX/RX retained");
        r.c.rank=8;hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(!stats.accepted,"fixed cross-node RX bottleneck cannot be hidden");
        if(world>16) {
            r.c.rank=16;hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
            Check(stats.accepted,"third node remains independently optimizable");
        }
        r.c.rank=0;
    }
    // No valid alternatives: never publish an unfinished target assignment.
    for(size_t f=0;f<r.choices.size();++f) r.paths[f*r.c.maxPaths+1].valid=0;
    hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);Check(!stats.accepted,"no-path fallback");
}
void HalfBaseline() {
    Rank r(0,8,8,512,65,hep::Fp8E4m3,hep::Bf16);
    r.state.phase=hep::DispatchExpand;r.matrix[1]=64;
    hep::PlanStats stats{};hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
    Check(stats.policy==1&&stats.after*2==stats.before,"retain useful fixed half baseline on tie");
    Check(r.choices[1].directBytes==r.choices[1].relayBytes,"50/50 byte split supported");
}
void WaterOracle() {
    uint64_t seed=79;
    auto next=[&] {seed=seed*6364136223846793005ULL+1;return seed>>32;};
    for(uint32_t it=0;it<120;++it) {
        Rank r(0,8,8,1024,7,hep::Bf16,hep::Bf16);
        r.state.phase=hep::DispatchExpand;r.c.matrixRecordBytes=64;
        for(auto& cap:r.capacities) cap=250+(next()%8)*250;
        for(uint32_t s=0;s<8;++s) {
            r.matrix[s*hep::CountPitch(r.c)+8+1]=next()%4096;
            r.matrix[s*hep::CountPitch(r.c)+8+2]=next()%4096;
            for(uint32_t d=0;d<8;++d) if(s!=d) {
                r.matrix[s*hep::CountPitch(r.c)+d]=next()%100;
                r.paths[(s*8+d)*3+1].valid=next()%4!=0;
            }
        }
        // Independent minimum-required-spill oracle, integer service-time bound.
        auto feasible=[&](uint64_t t) {
            uint64_t ports[16]{};
            for(uint32_t s=0;s<8;++s) {
                ports[2*s]=r.matrix[s*hep::CountPitch(r.c)+9];
                ports[2*s+1]=r.matrix[s*hep::CountPitch(r.c)+10];
                for(uint32_t d=0;d<8;++d) if(s!=d) {
                    const auto b=r.matrix[s*hep::CountPitch(r.c)+d]*64;
                    const auto budget=t*r.capacities[s*8+d]/1000;
                    const auto spill=b>budget?((b-budget+63)/64)*64:0;
                    if(spill&&!r.paths[(s*8+d)*3+1].valid) return false;
                    ports[2*s]+=spill;
                    // RX sums initialized separately below to avoid overwriting.
                }
            }
            for(uint32_t d=0;d<8;++d) for(uint32_t s=0;s<8;++s) if(s!=d) {
                const auto b=r.matrix[s*hep::CountPitch(r.c)+d]*64;
                const auto budget=t*r.capacities[s*8+d]/1000;
                ports[2*d+1]+=b>budget?((b-budget+63)/64)*64:0;
            }
            for(uint32_t p=0;p<16;++p) if(ports[p]*1000>t*r.capacities[64+p]) return false;
            return true;
        };
        hep::PlanStats stats{};hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        uint64_t lo=0,hi=stats.before;
        while(lo<hi) {auto mid=(lo+hi)/2;if(feasible(mid)) hi=mid;else lo=mid+1;}
        Check(stats.after>=lo&&stats.after-lo<=(stats.before+255)/256,"water search bound vs exact oracle");
    }
    // Reported step0 rank1 row; other rows cannot determine the maximum here.
    for(uint64_t stride:{5312ULL,10240ULL}) {
        Rank r(0,8,8,8192,7,hep::Bf16,hep::Bf16);
        r.c.matrixRecordBytes=stride;r.state.phase=hep::DispatchExpand;
        const uint64_t row[]={818,696,757,672,556,792,697,520};
        for(uint32_t d=0;d<8;++d) r.matrix[hep::CountPitch(r.c)+d]=row[d];
        hep::PlanStats stats{};hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        Check(stats.moves==5&&stats.after*100<stats.before*77&&stats.after*100>stats.before*76,"step0 finer split");
        std::printf("WATER_STEP0_PASS stride=%lu before=%lu after=%lu moves=%lu\n",stride,stats.before,stats.after,stats.moves);
    }
    std::puts("WATERFILL_PASS bounded=8 aligned=64 shared_tx_rx=1 (model only)");
}

void Random() {
    uint64_t seed=43;
    auto next=[&] {seed=seed*6364136223846793005ULL+1;return seed>>32;};
    for(uint32_t world:{8U,17U,32U}) {
        Rank r(0,world,8,world*100,65,hep::Fp8E4m3,hep::Bf16);
        for(uint32_t it=0;it<60;++it) {
            r.state.phase=it%2?hep::DispatchExpand:hep::CombinePrimary;
            std::fill(r.matrix.begin(),r.matrix.end(),0);
            for(auto& cap:r.capacities) cap=500+(next()%4)*500;
            for(uint32_t s=0;s<world;++s) {
                for(uint32_t d=0;d<world;++d) if(s!=d) r.matrix[s*hep::CountPitch(r.c)+d]=next()%20;
                r.matrix[s*hep::CountPitch(r.c)+world+1]=next()%1024;
                r.matrix[s*hep::CountPitch(r.c)+world+2]=next()%1024;
                for(uint32_t d=0;d<world;++d) {
                    auto* p=&r.paths[(s*world+d)*r.c.maxPaths];p[1].valid=(s!=d&&s/8==d/8&&next()%3!=0);
                    const uint32_t h=(s/8)*8+(s+1)%8;
                    if(h<world&&h!=s&&h!=d&&s/8==d/8) p[2]={1,1,h,s*world+h,h*world+d};
                }
            }
            hep::PlanStats stats{};hep::Plan(r.c,r.mem(),true,&stats);Verify(r,stats);
        }
    }
}
}
int main(int argc,char**) {
    try {
        for(uint32_t cap:{0U,1U,333U,1000U,2000U}) for(uint64_t t:{0ULL,1ULL,999ULL,1000ULL,100001ULL}) {
            const auto b=hep::ByteBudget(t,cap);Check(hep::Time(b,cap)<=t,"budget inverse upper bound");
            if(cap) Check(hep::Time(b+1,cap)>t,"budget inverse tightness");
        }
        for(uint32_t w:{8U,16U,32U,64U,128U}) for(uint32_t p:{1U,2U}) Hot(w,p,argc>1);
        HalfBaseline();Random();WaterOracle();
        std::puts("GLOBAL_PLAN_SUITE_PASS scope=physical_node (CPU model, not hardware or end-to-end speedup)");return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"GLOBAL_PLAN_FAIL %s\n",e.what());return 1;}
}
