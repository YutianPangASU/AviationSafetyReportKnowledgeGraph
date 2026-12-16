# Changelog

## 0.4

### Corrected

Releases 0.1 to 0.3 read NTSB dewpoints stored as 0 °F as measurements. Most are missing readings. The
scripts dropped a record only when the temperature was 0 °F as well, so 5,547 of the 39,770 accidents with
both a chain and weather were read as very dry air. This overstated icing discrimination by about 0.03 in
AUC. The same error is in versions 1 to 3 of arXiv:2610.35658. Version 4 corrects it and explains it in
Section 5.5 and Table 11.

The fix is in commit [0fc3c26](https://github.com/YutianPangASU/AviationSafetyReportKnowledgeGraph/commit/0fc3c26),
which corrects the released scripts and replaces the results in `physics/out/`. Commit
[ed713fd](https://github.com/YutianPangASU/AviationSafetyReportKnowledgeGraph/commit/ed713fd) first computed the
corrected results.

| Result | 0.1 to 0.3 | 0.4 |
|---|---:|---:|
| Accidents with a chain and weather | 39,770 | 34,223 |
| Icing accidents among them | 1,205 | 1,136 |
| Icing model AUC | 0.612 | 0.583 |
| Logistic regression AUC | 0.642 | 0.614 |
| P(engine power loss), icing weather | 0.3074 | 0.3052 |
| P(engine power loss), with carburetor heat | 0.2875 | 0.2889 |
| P(engine power loss), with drier air | 0.3006 | 0.2990 |
| Transitions rejected by the icing guard | 2.3% | 0.6% |
| Later years, hybrid AUC | 0.586 | 0.580 |
| Later years, raw weather AUC | 0.597 | 0.596 |
| Probability of necessity, icing | 0.41 to 0.71 | 0.56 to 0.60 |
| Probability of necessity, power loss and icing known | 0.29 to 0.50 | 0.39 to 0.42 |

Two conclusions changed. On later years a fit on raw weather is now slightly better than the hybrid
(p = 0.044, before 0.17). The counterfactual no longer separates the four named accidents. The loss of
control study and the extracted chains are unaffected.

To reproduce the earlier results, use release 0.3. `physics/check_kbs_cases.py` prints the main icing results
with and without the affected records.

### Added

- `physics/run_physics.py` reruns the whole physics analysis.
- `physics/make_kbs_figures.py` draws the figures of version 4, and `physics/check_kbs_cases.py` reproduces its
  two case studies.

### Changed

- `physics/metar_control.py` downloads station files from the new NOAA address. The old one now returns a web page.
- The README follows the section, table and figure numbers of version 4.

## 0.3, 0.2 and 0.1

See the [release notes](https://github.com/YutianPangASU/AviationSafetyReportKnowledgeGraph/releases). These releases
carry the error described above.
