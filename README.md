# shapeic
SHAPEIC: Systematic and Hierarchical Analog Platform for Exploration of Integrated Circuits


## Roadmap

### Analysis

- [x] Small-signal AC analysis (adaptive sweep: DC gain, BW, UGF, PM)
- [ ] Staged AC analysis over the candidate pool: run the cheapest metric
      (DC gain, a single solve at `s = 0`) on every candidate first, and send
      only the survivors to the frequency-dependent metrics (BW, UGF, PM).
      Study which metric order prunes the most for the least cost.
  - Each candidate already stops early in the fixed order
    gain → BW → UGF → PM, but only for `AnalysisTargets` set on the
    `AcAnalysis`. Bounds declared through `MacroSpecification` are applied only
    after the full sweep, so they never trigger that early stop.
- [ ] DC and transient verification by simulation (first alternative to native
      analyses): simulate only the candidates that survived the AC exploration.
  - Caveat: if a Pareto selection is applied first, it is optimal for the AC
    metrics only. Candidates that would be better once DC/transient are
    considered may already have been discarded.
- [ ] DC analysis
- [ ] Transient analysis

### Design & Exploration

- [ ] Interactive GUI
- [ ] Real area estimation: replace the current `length + width` proxy with
      the area of the generated PCell. Extract an area function or area LUT
      during the layout-aware LUT build and query it for each primitive
      configuration `(L, Wf, nf)`.
- [ ] Layout-aware exploration
  - [x] Local primitive parasitics from physical LUTs (`G + sC` stamping)
  - [ ] Series metal resistance (resistive-aware physical LUT schema)
  - [ ] Inter-primitive routing parasitics
  - [ ] Single-pass layout-aware exploration: run the layout-aware analysis from
        the start instead of electrical first and layout-aware second. Compare
        it with the current two-step flow for runtime and for which candidates
        are found.

### Lookup Tables

- [ ] Benchmark 5D LUTs (with `finger_width`) against 4D LUTs: accuracy against
      SPICE, size, generation time, and the effect on exploration results.
- [ ] Adaptive mesh for LUT generation and exploration: sample more densely
      where the device behaviour changes quickly. Check whether it improves
      interpolation accuracy for the same table size, or reduces size for the
      same accuracy.

### ShapeIC-Cellkit

- [ ] More primitives
- [ ] More macros


## Publications

ShapeIC builds upon the methodology developed in the following works:

* D. Arévalos, J. Marin, K. Herman, J. Gomez, S. Wallentowitz, and C. A. Rojas,
  **“A Topology-Independent and Scalable Methodology for Automated LDO Design Using Open PDKs,”**
  *Electronics*, vol. 14, no. 17, 3448, 2025.
  [Paper](https://www.mdpi.com/2079-9292/14/17/3448) · [DOI](https://doi.org/10.3390/electronics14173448)

* D. Arévalos, J. Marin, K. Herman, and C. A. Rojas,
  **“Leveraging Lookup Tables for Efficient LDO Design Exploration using Open-Source CAD Tools and IHP-Open130-G2 PDK,”**
  *2024 31st International Conference on Mixed Design of Integrated Circuits and System (MIXDES)*, pp. 124–129, 2024.
  [IEEE Xplore](https://ieeexplore.ieee.org/document/10614033) · [DOI](https://doi.org/10.23919/MIXDES62605.2024.10614033)
