# Scientific and reproducibility limitations

- Models A and B are candidate conventions; physical reconciliation and official SiQAD execution remain outstanding. SQD files do not implement the external control potentials or clamps.
- Corner tests are not a continuous uncertainty certificate. Exactness is numerical at 1e-10 eV in the original model.
- Adaptive optimisation repeats the same geometry problem for margin/robust labels; 96 records are not 96 independent geometries. Optimised control vectors and solver logs were not saved by the original M09 script.
- B12 FA K2/K3 records were overwritten; no fabricated replacements are included. B18/B19 negative signed robustness surrogates are not exact negative radii.
- Published architecture benchmarking, retuned single-site baseline, full-text novelty clearance and physical electrode realisation remain incomplete.
- Archived scripts and data are preserved, not silently corrected. Historical scripts may have external dependencies or overwrite results. Only the selected replay is checked by the supplied runner.
