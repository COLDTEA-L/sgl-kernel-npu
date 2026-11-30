#pragma once
#include <cstdint>
#include <vector>
namespace hep {
inline std::vector<int> Schedule(uint32_t rank,uint32_t world) {
    const uint32_t size=world+(world%2);
    std::vector<uint32_t> ring(size);
    for(uint32_t i=0;i<size;++i) ring[i]=i;
    std::vector<int> result;
    for(uint32_t round=0;round<size-1;++round) {
        int peer=-1;
        for(uint32_t i=0;i<size/2;++i) {
            uint32_t a=ring[i],b=ring[size-1-i];
            if(a==rank&&b<world) peer=b;
            if(b==rank&&a<world) peer=a;
        }
        result.push_back(peer);
        uint32_t last=ring.back();
        for(uint32_t i=size-1;i>1;--i) ring[i]=ring[i-1];
        ring[1]=last;
    }
    return result;
}
}
