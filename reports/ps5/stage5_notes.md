# Stage 5 decision and execution notes

## Initial state

- Current branch at start: `ps5-cnn-hdr`.
- Existing worktree state includes user changes and untracked data/reports. These are preserved and will not be staged or committed.
- No files had been edited for Stage 5 before Stage A began. Stage A added the sweep runner, cache ignore file, report, and these notes.
- No Python jobs were active at the initial Stage 5 check.
- `reports/ps5/cache/` did not exist. The prior `hdr_cnn_full_b95.csv` contains no raw predictions or MSE values, so historical MSE for the nine earlier channels is unavailable and will be skipped as requested.

## Stage A results

- Completed the LuxoDoubleChecker R/G/B sweep for parity 0, with 2,723,875 embeddable pixels per channel and all 33 (channel, B) rows flushed to `reports/ps5/stage5_bias_sweep.csv`.
- Raw mapped prediction caches are `int64` arrays before bias subtraction and uint16 clipping. The three `.npy` files are ignored by the new `reports/ps5/cache/.gitignore`.
- The prior nine-channel report has no raw predictions; no historical MSE was available, so it was skipped as instructed.
- Per-channel MSE minima, using the smallest-B tie break:
  - R: B=89, MSE 700.480918; at B=95, MSE 731.541885.
  - G: B=88, MSE 1063.436749; at B=95, MSE 1109.534248.
  - B: B=86, MSE 12698.089191; at B=95, MSE 12777.154333.
- The complete MAE/MSE/fraction sweep is in the CSV; the raw prediction passes took 144.449 s (R), 144.110 s (G), and 140.589 s (B).

## Stage B rule

`max(B_mse)-min(B_mse) = 89-86 = 3`, greater than 2. Therefore choose one stored byte per channel and pass, with 8 side-information bits per pass.

- The byte is the cover’s median signed raw mapped CNN error over that pass’s embeddable pixels, rounded to nearest integer with ties away from zero and clipped to [0,255], per the user’s rule.
- On the Stage A covers, these bytes are R=89, G=88, B=88. Their MSEs are respectively 700.480918, 1063.436749, and 12701.659223, compared with B=95 MSEs 731.541885, 1109.534248, and 12777.154333. Mean MSE is 4821.858963 versus 4872.743489 (a reduction of 50.884525, about 1.044%).

## Stage C implementation decisions

- Work is on branch `ps5-cnn-predictor`, created from the initial `ps5-cnn-hdr` branch with all pre-existing changes left unstaged.
- Expose `predictor` as a keyword-only argument at the end of `embed_uint16` and `extract_uint16`, defaulting to `"four"`; do not reorder or otherwise change existing positional parameters.
- `"cnn"` is supported only with `method="enc"` or `"enc_gt"` and `two_pass=False`; reject the other combinations before embedding/extraction.
- CNN targets are the selected parity’s interior pixels. For parity 0, the sparse CNN input is built only from parity-1 carrier pixels. Borders are not embeddable and retain their original values; the adapter output has no predictions outside the interior.
- The decoder caller must explicitly supply `predictor="cnn"`; this choice is run/configuration information, not stored as a predictor identifier. In the byte-bias mode, the 8-bit bias is stored immediately before the existing 82-bit ordered-method extension and read by the CNN decoder. No such bits are added for `"four"`.
- Keep the legacy dataclass fields unchanged so the canonical metadata hashes for default-four runs remain reproducible.
- Before source edits, recorded eight marked-carrier and canonical legacy-metadata hashes in `tests/hdr/fixtures/hdr_four_hashes.json`: two fixed carriers × two ordered methods × both pass modes, each with a 10,000-bit deterministic payload. Metadata hashing includes all legacy dataclass fields and hashes ndarray dtype, shape, and bytes.
- Add `tests/hdr/test_hdr_cnn_predictor.py`; run the complete `python -m pytest -q tests/hdr` suite once, and a second time only if a fix is needed.

### Stage C implementation progress

- Added `src/hdr/predictor.py` and integrated the `"cnn"` path into `hdr_embed.py` and `hdr_extract.py`. The default `"four"` path keeps the original fixed-header layout; the CNN-only bias byte is inserted before the existing extension and contributes 8 bits to capacity accounting.
- The decoder reads that byte from the header and supplies it to the same integer CNN mapping. A CNN request for a baseline/legacy header or any two-pass stream is rejected.
- The initial focused test collection found a circular import (`hdr_embed` → predictor → HDR CNN → `hdr_roundtrip` → `hdr_embed`). The CNN backend imports are now lazy inside the CNN-only helper. The focused pre-change-hash tests then passed: 9 passed.
- CNN integration tests now pass: 16 passed in 44.06 s, covering pre-change hashes, default/explicit-four equivalence, cover/marked parity-0 prediction invariance, exact image and message recovery on synthetic and real 512×512 crops for both ordered methods, and unsupported-option errors. The first run exposed an incorrect test assertion that treated a whole column slice as one checkerboard parity; correcting the test to use `(row + column) % 2` resolved it.
- The complete `python -m pytest -q tests/hdr` suite passed: 109 passed in 475.32 s (93 pre-existing tests plus 16 new CNN predictor tests). This was the only full HDR-suite run.
- Stage D was not run. The existing comparison runner has no predictor CLI option; its exact one-off invocation can wrap its embed/extract calls with the new API’s predictor keyword and write separate `four` and `cnn` report directories. The CNN side-information count is 8 bits for this single pass.

## Stage D

Do not run the trial. After Stage C, provide only its command and report fields as requested.
