#include "channel_protocol.h"
#include <array>
#include <cstdio>
#include <stdexcept>

namespace {
void Check(bool value,const char* message) {
    if(!value) throw std::runtime_error(message);
}
// CPU model of documented per-bit notify semantics, not an SDK emulator.
// Four slots deliberately reproduce the resource boundary in the NPU report.
struct Mailbox {
    std::array<uint16_t,4> flags{};
    std::array<uint64_t,2> variables{};
    void Record(uint32_t slot,uint16_t mask) {flags.at(slot)|=mask;}
    void Write(uint32_t var,uint64_t value,uint32_t slot,uint16_t mask) {
        variables.at(var)=value;Record(slot,mask);
    }
    bool Wait(uint32_t slot,uint16_t mask) {
        auto& bits=flags.at(slot);
        if((bits&mask)!=mask) return false;
        bits&=uint16_t(~mask);return true;
    }
};
void Test(uint32_t addressFirst,bool metadata) {
    using namespace hep::channel;
    Mailbox box;
    for(uint32_t epoch=1;epoch<=100;++epoch) {
        const uint64_t address=0x100000ULL+epoch*512;
        // Include nonzero->zero transitions: stale errors must not poison the
        // next handshake, and an early address alone must not permit payload.
        const uint64_t error=epoch%3==0?1:0;
        if(metadata) {box.Record(Ready,1);box.Record(Metadata,1);}
        box.Record(Payload,1);
        Check(!box.Wait(AddressAndError,AddressAndErrorMask),"unrelated slot satisfied address/error wait");
        auto sendAddress=[&]{box.Write(0,address,AddressAndError,AddressMask);};
        auto sendError=[&]{box.Write(1,error,AddressAndError,ErrorMask);};
        if(addressFirst) sendAddress();else sendError();
        Check(!box.Wait(AddressAndError,AddressAndErrorMask),"one variable prematurely released payload");
        if(addressFirst) sendError();else sendAddress();
        Check(box.Wait(AddressAndError,AddressAndErrorMask),"both variables did not release wait");
        Check(box.variables[0]==address&&box.variables[1]==error,"stale address/error observed");
        Check(box.flags[AddressAndError]==0,"consumed bits leaked into next epoch");
        Check(!box.Wait(AddressAndError,AddressAndErrorMask),"stale completion released a second wait");
        if(metadata) {
            Check(box.Wait(Ready,1)&&box.Wait(Metadata,1),"other slots were cleared");
        }
        Check(box.Wait(Payload,1),"payload fence was cleared by address wait");
    }
}
}
int main() {
    try {
        for(bool metadata:{false,true}) for(uint32_t first:{0U,1U}) Test(first,metadata);
        Mailbox box;
        bool rejected=false;
        try {box.Record(4,1);} catch(const std::out_of_range&) {rejected=true;}
        Check(rejected,"four-slot boundary not enforced");
        // Demonstrate why two signals with the SAME mask are insufficient.
        box.Record(hep::channel::AddressAndError,hep::channel::AddressMask);
        box.Record(hep::channel::AddressAndError,hep::channel::AddressMask);
        Check(box.Wait(hep::channel::AddressAndError,hep::channel::AddressMask),"first shared bit missing");
        Check(!box.Wait(hep::channel::AddressAndError,hep::channel::AddressMask),"duplicate bits incorrectly counted as two events");
        std::puts("CHANNEL_PROTOCOL_PASS slots=4 address_error_mask=3 (CPU bitmask model; no CCU execution)");
        return 0;
    } catch(const std::exception& error) {std::fprintf(stderr,"CHANNEL_PROTOCOL_FAIL %s\n",error.what());return 1;}
}
