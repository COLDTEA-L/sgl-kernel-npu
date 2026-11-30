"""Independent CPU PyTorch oracle for the BF16 codec shared with AIV."""
import ctypes
import sys

import torch


library = ctypes.CDLL(sys.argv[1])
library.encode_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
generator = torch.Generator().manual_seed(20261130)
bits = torch.randint(-(2**31), 2**31, (200000,), dtype=torch.int32, generator=generator)
source = bits.view(torch.float32)
actual = torch.empty_like(bits, dtype=torch.int16)
library.encode_bf16(source.data_ptr(), actual.data_ptr(), source.numel())
expected = source.to(torch.bfloat16).view(torch.int16)
ordinary = ~torch.isnan(source)
assert torch.equal(actual[ordinary], expected[ordinary]), "BF16 rounding differs from PyTorch"
nan_bits = actual[~ordinary].to(torch.int32) & 0xffff
assert torch.all((nan_bits & 0x7f80) == 0x7f80) and torch.all((nan_bits & 0x7f) != 0)
print("TORCH_BF16_ORACLE_PASS samples=200000 (NaN payloads need not match)")
