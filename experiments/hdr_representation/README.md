# Real HDR Representation Experiment

This experiment evaluates the existing HALF/FLOAT representation utilities on real scanline EXR files.

Run:

```powershell
python -m experiments.hdr_representation.run_experiment
```

It reads all `datasets/hdr/*.exr` files without resizing or RGB/grayscale conversion and writes:

- `reports/hdr/real_image_representation.json`
- `reports/hdr/real_image_representation.csv`

The script reuses `src/hdr/bitcast.py`, `src/hdr/ordered_map.py`, and `src/hdr/decompose.py`.
It does not modify the EXR images, grayscale pipeline, model weights, existing comparison reports, or
the existing CNN predictor.
