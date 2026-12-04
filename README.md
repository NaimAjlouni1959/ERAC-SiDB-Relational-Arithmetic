# ERAC — SiDB relational arithmetic

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24842315.svg)](https://doi.org/10.5281/zenodo.24842315)

Research artifact accompanying manuscript V2.0 (conditional research draft). All data are computationally generated, not measured device data.

## Quick start (Windows Anaconda Prompt or Linux)

Use Python 3.11 or newer compatible with the pinned dependencies. The versions in requirements.txt describe the packaging environment, not a verified historical environment for every experiment.

```sh
python -m pip install -r requirements.txt
python verify.py
python replay.py
```

The replay copies the necessary scripts and archived inputs into `replay_output/`, runs M06 and M09, and compares their outputs against archived JSON. It does not overwrite the source data. Full historical replay is not claimed. Floating-point differences are compared with tolerance; solver outcomes can depend on version.

## Contents
- `research/`: unchanged original Python scripts and JSON outputs, colocated to preserve relative paths.
- `tables/`: CSV exports of fixed/adaptive corner results, radii and geometry/control data.
- `figures/`: archived M07 PNG/SVG figures (not a complete V2 figure regeneration).
- `fixtures/`: geometry-only SQD drafts, Python reference results and blank simulator comparison template. Not independently verified.
- `docs/`: scientific and reproducibility limitations. The manuscript itself is not included in this repository.

## Main results
At the adopted nominal point, six differential candidates pass Model A. Fixed controls fail exact correctness at all 96 differential corner cases. Adaptive optimisation gives 0/96 exact Model A cases and 96/96 Model B cases (six control-labelled records, only three distinct geometry optimisation problems). These are model-dependent finite corner tests, not physical certification or continuous-domain guarantees.

## Historical workflow
`erac_level_b_initial.py` and B06–B19 contain abstract relations, geometric searches, auxiliary optimisation and differential synthesis. M04 and M04-R1 evaluate stability and chemical potential; M06 compares fixed-control corners; M09 evaluates adaptive compensation. Run historical scripts only in a separate copy: they overwrite sibling JSON. B12 continuation overwrites earlier FA entries. M05 regeneration requires external N2 template and SiQAD distribution archives, intentionally excluded; prepared fixtures are supplied instead. M07 generation requires Pandoc and historical fixture archive; its outputs are supplied, but its original packaging script is not a standalone replay target. No third-party simulator executable or descriptor is redistributed.

## Licence
Source code (`*.py`) is released under the MIT License (`LICENSE`). Data, figures, tables and fixtures are released under CC BY 4.0 (`LICENSE-DATA`).

## Citation
Please cite this artifact using `CITATION.cff` or its Zenodo DOI: version 2.0.0 is [10.5281/zenodo.24842316](https://doi.org/10.5281/zenodo.24842316); the all-versions (concept) DOI is [10.5281/zenodo.24842315](https://doi.org/10.5281/zenodo.24842315). Do not claim independent SiQAD verification; see docs/LIMITATIONS.md.
