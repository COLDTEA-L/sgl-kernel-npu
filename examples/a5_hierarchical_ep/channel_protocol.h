#pragma once
#include <cstdint>

namespace hep {
// CCU channel notifyNum is not a portable allocation request. The reported
// CANN 9.3 transport exposes four local CKEs; stay within indices 0..3.
namespace channel {
constexpr uint32_t Ready = 0;
constexpr uint32_t Metadata = 1;
constexpr uint32_t AddressAndError = 2;
constexpr uint32_t Payload = 3;
constexpr uint32_t SlotsUsed = 4;
constexpr uint16_t AddressMask = 1U << 0;
constexpr uint16_t ErrorMask = 1U << 1;
constexpr uint16_t AddressAndErrorMask = AddressMask | ErrorMask;
static_assert(Ready < SlotsUsed && Metadata < SlotsUsed &&
              AddressAndError < SlotsUsed && Payload < SlotsUsed);
static_assert((AddressMask & ErrorMask) == 0 && AddressAndErrorMask == 3);
// Both writes must arrive before reading either variable or sending payload.
// Do not reuse the same bit for both: two arrivals can coalesce into one bit.
// The reciprocal payload fence protects the next phase/epoch from overwriting
// the current variables before every peer has consumed them.
}
}
