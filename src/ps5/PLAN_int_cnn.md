# Design plan: bit-exact integer CNNP predictor

**Status:** proposal only. No predictor, weights, tests, or existing files are
changed by this plan. Implementation starts only after approval.

## Scope and sources

Implement a deterministic integer inference path for the CNNP defined in
[`model/cnnp.py`](../../model/cnnp.py), using the existing checkpoint
[`model_parameter/model_state.pth`](../../model_parameter/model_state.pth) and
NumPy weights [`code/cnnp_weights.npz`](../../code/cnnp_weights.npz) as
sources. The predictor will reproduce the model's padding, branch sums,
LeakyReLU placements, and parity-specific input construction. It will emit
integer rounded predictions, without changing the existing float model or
grayscale embedding/extraction code.

The two existing weight sources have matching tensor names and shapes. The
largest observed absolute weight is about 1.848 (`conv4.2.weight`), so signed
Q1.14 weights fit in int16. The final serialized integer weights and biases
will be a new, canonical artifact; neither existing float weight file will be
overwritten.

## Proposed fixed-point format and integer operations

| Quantity | Representation | Scale |
|---|---:|---:|
| Input pixels and every stored activation | signed int64 | `2^12` |
| Convolution weights | signed int16 | `2^14` |
| Convolution bias | signed int64 accumulator units | `2^(12+14) = 2^26` |
| Convolution accumulator | signed int64 | `2^26` |

Pixels remain in their current 0–255 range; no normalization is introduced.
The source input is converted exactly by multiplying the integer pixel by
`2^12`. Each layer's activation is retained at the common `2^12` scale.
Weights are quantized once to Q1.14. Biases use the product scale, so they can
be added to the convolution sum before requantization.

Quantization will be generated from the exact IEEE-754 binary32 parameter
bits, with integer significand/exponent arithmetic and one specified
round-half-up rule. Runtime inference reads only the resulting integer
parameters. This avoids making the serialized integers dependent on Python,
PyTorch, NumPy, or their floating-point rounding behavior.

For a convolution:

1. Multiply Q12 int64 activations by Q14 int16 weights and accumulate in
   signed int64 at Q26.
2. Add the Q26 int64 bias.
3. Requantize by dividing by `2^14`, rounding half-up using integer
   arithmetic; the result is Q12 int64.
4. Apply LeakyReLU only where the current model does: after each `.0`
   convolution. For a negative activation, compute `round_half_up(x / 100)`
   with signed integer division; nonnegative activations pass through.
5. Add branch outputs exactly as Q12 integers. Do not requantize branch sums.

For any signed integer numerator `n` and positive denominator `d`, define
round-half-up (ties toward positive infinity) as
`floor((2*n + d) / (2*d))`, implemented with integer floor division. This
removes ambiguity for negative values and avoids relying on language-specific
right-shift behavior for signed integers. Final Q12 predictions are converted
to integer pixels with the same rule and `d = 2^12`; do not clip them unless
the existing predictor path itself clips them.

The architecture/padding to preserve is:

- `conv1`: `.0` is 3x3 valid; `.2` is 3x3 padding 1.
- `conv2`: `.0` is 5x5 padding 1; `.2` is 3x3 padding 1.
- `conv3`: `.0` is 7x7 padding 2; `.2` is 3x3 padding 1.
- Sum the three branch outputs.
- `conv4`: `.0` and `.2` are each 3x3 padding 1; add its output to the
  three-branch sum.
- `conv5`: `.0` is 3x3 padding 1; `.2` is 3x3 padding 1 and has one output
  channel. Return `.2` without an activation.

These settings produce the same spatial output as `CNNP`; the caller places
the prediction in the image interior as it does today.

## Independence from floating point and execution order

At inference time there are no floating-point operations: no float
normalization, parameter conversion, activation, reduction, thresholding, or
rounding. All convolution products and sums use the canonical integer arrays.
Given the stated no-overflow bounds, integer addition is exact and
order-independent, so different reduction orders, BLAS implementations,
thread counts, and CPU/GPU scheduling cannot change the result.

An implementation must not silently use saturating arithmetic, narrower
accumulators, or an approximation such as float32/int32 GPU dot products.
Platforms without exact signed int64 multiplication and addition must use a
correct multiword implementation or report unsupported; they must not return
approximate predictions.

Remaining sources of disagreement would be implementation/specification
errors: different weight artifacts or quantization rules, wrong padding or
parity input, an incorrect signed division/tie rule, accidental overflow,
intermediate saturation, or an unsupported accelerator path. Tests will
compare the canonical parameter artifact and every integer output, not merely
an error tolerance.

## Exact NumPy convolution and expected runtime

Use explicit int64 tap accumulation rather than float `matmul`, `einsum`,
convolution libraries, or any path that can dispatch a float kernel. For each
input channel and kernel offset, take the corresponding padded spatial view,
multiply it by the integer weight vector for all output channels using
`np.multiply(..., dtype=np.int64)`, and add it to an int64 output accumulator
using `np.add(..., dtype=np.int64)`. This loops over channels/kernel taps in
Python but vectorizes each exact integer update over output channels and
spatial positions. It avoids materializing a very large im2col matrix and does
not invoke BLAS.

For a 512x512 input, the model's valid/padded intermediate size is 510x510.
The convolution stack is approximately 14.8 billion multiply-accumulates
(about 29.5 billion scalar integer multiply/add operations) per pass. A
planning estimate for the explicit NumPy int64 implementation is **roughly
30–120 seconds per 512x512 pass on a modern desktop CPU**. This is an estimate,
not a measurement; the actual machine, memory bandwidth, and NumPy build may
change it substantially. Benchmark one pass after approval before committing
to this implementation strategy. If it is too slow, retain the exact integer
specification and consider a compiled integer kernel as a separate backend.

## Overflow analysis

Use int64 for both activations and accumulators; int32 activations are not
safe under the conservative full-range propagation below. The following
preliminary bounds were calculated from the current checkpoint, Q1.14
weights, Q12 activations, and input pixels in `[0, 255]`. For each output
channel, the recurrence bounds an accumulator by
`input_bound * sum(abs(qweight)) + abs(qbias)` and includes the bias.
LeakyReLU cannot increase the absolute bound. Branch sums add their respective
absolute bounds. Values shown are absolute upper bounds, not observed
activation maxima.

| Operation | Accumulator bound (Q26 units) | Output/merge bound (Q12 units) |
|---|---:|---:|
| Input | — | 1,044,480 |
| `conv1.0` | 46,744,462,232 | 2,853,056 |
| `conv1.2` | 1,849,161,098,458 | 112,863,837 |
| `conv2.0` | 85,946,630,902 | 5,245,766 |
| `conv2.2` | 2,795,309,643,236 | 170,612,161 |
| `conv3.0` | 129,346,844,774 | 7,894,705 |
| `conv3.2` | 3,517,144,461,985 | 214,669,462 |
| `conv1.2 + conv2.2 + conv3.2` | — | 498,145,460 |
| `conv4.0` | 394,291,609,412,768 | 24,065,649,989 |
| `conv4.2` | 17,392,124,986,320,643 | 1,061,531,066,060 |
| three-branch sum + `conv4.2` | — | 1,062,029,211,520 |
| `conv5.0` | 593,586,180,833,147,198 | 36,229,625,294,992 |
| `conv5.2` | 2,274,568,335,272,037,529 | 138,828,633,744,631 |

The largest listed accumulator is about 24.7% of `INT64_MAX` (approximately
4.05x headroom); the largest activation and branch sum also fit int64. The
bound includes the absolute sum of all products, so it bounds every partial
sum regardless of accumulation order. The final implementation must recompute
these bounds from the canonical integer parameter artifact using the exact
quantizer, assert them in a test, and add checks that fail explicitly if an
input violates `[0, 255]` or an intermediate exceeds its proved bound. No
overflow is allowed to wrap or saturate.

## Accuracy and RDH impact measurements

Quantization can change predictions near a half-integer even though integer
inference itself is deterministic. Do not claim that integer predictions will
match float-rounded predictions until measured. On each of the four standard
images (`Lena.bmp`, `Barbara.bmp`, `Peppers.bmp`, and `yacht.bmp`), for both
parity passes, record:

- Number of rounded prediction pixels that differ between integer and float
  CNNP, maximum absolute rounded-prediction difference, and locations of
  disagreements.
- Counts of float predictions within `1e-3`, `1e-4`, and `1e-5` of a
  half-integer, to identify numerically fragile pixels.
- Results against both the existing float path's `np.around` (ties-to-even)
  and a float reference rounded with the integer path's half-up rule. This
  separates fixed-point quantization error from the tie-rule change.
- For a fixed, reproducible 10,000-bit payload per image, embed with the float
  rounded predictions and with the integer predictions under otherwise
  identical settings. Report each marked-image PSNR and
  `integer PSNR - float PSNR` in dB, along with exact extraction/recovery
  results. Use the same payload, pass count, and method in both arms. Do not
  present these PSNR values as predictor-only error; they include the effect
  of changed embedding locations and shifts.

## Tests to add after approval

1. Test exact binary32-to-integer weight/bias quantization, including positive
   and negative tie cases, and verify that both existing weight sources
   produce the same canonical integer parameters.
2. Test integer convolution against a small scalar Python-integer reference
   for valid and padded kernels, including negative values and bias.
3. Test exact padding, layer output shapes, branch summation, and parity input
   construction for both passes.
4. Test LeakyReLU signed division and final half-up rounding at values just
   below, at, and above half steps, including negative ties.
5. Test the per-layer overflow bounds and explicit failure on invalid input
   range; assert no saturation or wraparound.
6. Test that repeated execution and a scalar reference produce bit-identical
   integer predictions. If a second accelerator/backend is added, run the
   same vectors against it and require bitwise equality.
7. Add a small end-to-end fixed-payload embedding/extraction test using the
   integer prediction path. Keep the four-image prediction-difference and
   10,000-bit PSNR evaluation as an explicit experiment/smoke test rather
   than making the routine unit suite slow.

## Approval boundary

This document is the design proposal only. No implementation, benchmark,
experiment, existing file modification, or change to the current CNNP
pipeline is authorized until approval.
