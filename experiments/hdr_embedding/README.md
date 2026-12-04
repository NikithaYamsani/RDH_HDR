# 16-bit HDR Reversible Data Hiding Prototype

This prototype converts HALF values to the conditional sign-bit ordered uint16 carrier,
embeds data with a deterministic four-neighbor integer predictor, and restores both
the carrier and original HALF bit patterns.

It uses no CNN, no RGB channel mixing, no resizing, and no HDR float conversion.

```powershell
python -m experiments.hdr_embedding.run_synthetic
python -m experiments.hdr_embedding.run_real_exr
```

Reports:

- `reports/hdr/embedding_synthetic.json`
- `reports/hdr/embedding_synthetic.csv`
- `reports/hdr/embedding_real.json`
- `reports/hdr/embedding_real.csv`
