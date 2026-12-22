# Fold-NVFP4 — analysis and quantization code

Code companion for the Fold-NVFP4 study. This repository is code-only: it
contains the module quantization helpers and analysis scripts. It does not contain the manuscript,
supplementary information, source tables, raw data, processed result matrices
or pre-registration records.

The data release — source tables, figure source data, processed per-sample
matrices, raw input tables and the FoldBench workbook — is archived at Zenodo:
https://doi.org/10.5281/zenodo.25510429. The manuscript and supplementary
information are not included in this repository or in the data release.

## Layout

| Path | Contents |
|---|---|
| `quantization/` | NVFP4/A4 quantization helper modules |
| `analysis/` | Metrics, statistics and analysis scripts |
| `requirements.txt` | Python dependencies |

## Requirements

```bash
pip install -r requirements.txt
```

The analysis scripts expect the source tables and processed data from the
Zenodo release. Quantization helpers follow the upstream Boltz-2 / torchao
interfaces; retain the upstream licence and attribution when reusing them.

## Licence

MIT for the code; third-party components retain their upstream licences.
