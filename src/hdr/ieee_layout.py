from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class IEEELayout:
    dtype: Literal["float16", "float32"]
    bits_dtype: Literal["uint16", "uint32"]
    bits: int
    sign_bits: int
    exponent_bits: int
    mantissa_bits: int

    @property
    def sign_mask(self) -> int:
        return 1 << (self.bits - 1)

    @property
    def exponent_mask(self) -> int:
        return ((1 << self.exponent_bits) - 1) << self.mantissa_bits

    @property
    def mantissa_mask(self) -> int:
        return (1 << self.mantissa_bits) - 1


HALF_LAYOUT = IEEELayout("float16", "uint16", 16, 1, 5, 10)
FLOAT_LAYOUT = IEEELayout("float32", "uint32", 32, 1, 8, 23)
