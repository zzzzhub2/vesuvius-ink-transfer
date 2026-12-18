# Data card

Version 1.0 · 17 December 2026

## Transferred grids

Each `dataset/<segment>.npz` is in the level-three surface-volume frame identified in [the catalog](complete_layers.json). The grid is y, x. For every supervised center in the 2.215–2.403 µm source, we interpolate a TIFXYZ cell, apply the official source-to-target affine in x, y, z order and invert nearby patches on the 8.64–9.366 µm mesh. Each TIFXYZ grid step spans 20 surface samples. A level-three image center i is mapped to (8i + 4) / 20. The inverse operation returns 20u / 8 − 0.5.

Four-corner interpolation rejects invalid cells and large source jumps. The inverse search rejects ambiguous nonlocal neighbors and compares up to four patches adjoining the nearest node. We drop residuals over three target voxels, out-of-frame coordinates and cells with an empty CT depth profile. A round trip through a fitted affine serves as a separate baseline. Geometry consistency alone cannot prove ink or eliminate all wrong-sheet matches.

[Transfer counts](results/data.csv) start with 4,299,200 source observations. Of 4,283,609 projections accepted geometrically, 271 landed outside CT support. Among cells with at least six observations, 79,687 have at least half their votes for ink. The map retains all accepted votes so users can change the support threshold.

| Array | Type | Meaning |
| --- | --- | --- |
| count | uint16 | Accepted observations per target cell |
| hits | uint16 | Accepted observations marked ink |
| validation | uint16 | Source observations flagged for validation |
| active | bool | At least one nonzero CT layer |
| split | uint8 | Supervision class used for exclusion |

| Split | Cells | Interpretation |
| ---: | ---: | --- |
| 0 | — | Outside support or fewer than six observations |
| 1 | 82,031 | Unflagged in a source with validation flags |
| 2 | 123,397 | Entirely validation-flagged |
| 3 | 613 | Mixed flags, quarantined |
| 4 | 79,830 | No published validation array in this snapshot |

Default export uses split 1 for training and split 2 for validation. Split 4 requires explicit opt-in. For a new study, first separate entire objects and prevent overlapping physical surfaces from crossing folds. A pixel mask alone cannot prevent receptive-field overlap. Fine observations with the same source are correlated. A cell with zero votes has unknown class.

The five [round-trip controls](results/roundtrip.csv) use 78,429 native supervised positions. All four methods use the same vote threshold. Absent transfers count as missed ink when the source says ink. The affine and shift baselines fit geometry every 30 source pixels without using ink values. These controls measure registration fidelity to related labels. Do not add the five native masks to the observation totals as independent labels.

## Experimental weak labels

The catalog had 29 paired, unannotated surfaces on PHerc. 139 and 17 on PHerc. 814. A [screen](results/pairs.csv) counted pixels above 175 and 130 respectively in the primary and secondary maps. For each papyrus we chose the four highest counts among images below the 30 million pixel processing limit. The two scans have different acquisitions and share surface geometry. The source scores were already public.

The primary score is on a 2.399 µm surface. We resize the paired 1.129 µm L1 score to that normalized frame. Positive candidates require primary intensity ≥217, local secondary minimum ≥102 over a 5 by 5 window, sum ≥380, and a component of at least 40 pixels. Local background candidates require both local maxima below 45, nonzero map support above 3, and nearby positive candidates within a 121 by 121 window. We randomly cap background at twice the candidate ink count per surface, seeding from its numeric ID.

On [nine previously labeled surfaces](results/paired_validation.csv), 113,676 of 121,393 selected positives agreed with the annotations, or 93.64% precision and 17.22% recall. For nearby background, 337,955 of 359,344 agreed, or 94.05% precision for that class. The primary cutoff alone reached 90.69% precision and 46.81% recall. The paired rule deliberately sacrifices coverage. Performance varies by surface, including a case without any selected ink. This check precedes physical exclusion. No accuracy estimate is available on the eight new areas themselves.

### Physical exclusion

We compare only points in the same high-resolution CT frame. References include valid source positions from the nine labeled surfaces, plus the native 9.362 µm masks on five of them mapped back to that frame. We also exclude near-duplicates across selected segments, processing segment IDs in ascending order on each papyrus.

We round coordinates to 32-voxel cubes. Two points' rounding errors can total no more than 32√3 voxels. We add that margin to 250 / 2.399 before testing distances between rounded centers. This bound concerns coordinates in the published transforms. It cannot correct unknown scan registration errors, missing geometry or unlisted annotations. Neighboring positions on the same surface are retained. No claim of discovery priority follows from the catalog.

After 1,288 invalid positions and 1,101,043 proximity exclusions, the [extension](results/extension.csv) contains 6,463,951 sparse positions. Files under `weak/` have shape, y, x, positive, primary and secondary. Each row stores a candidate class and the two original aligned scores. Only listed pixels are assigned. Avoid turning unobserved areas into negatives. These labels should remain separate from manual or transferred labels.

## Evaluation

We matched a balanced sample of proposals from the four PHerc. 814 surfaces to public 9.362 µm predictions. For each model and segment we divide the class mean difference by the square root of the average class variance plus 0.0001. We clip the across-segment median at zero, square it and normalize across the four predictors. The sample size is 224,648 after geometry filters. [Weights and per-segment effects](results/weights.json) are included.

We score the four assessment surfaces with fixed weights. Average precision uses bilinearly sampled scores, grouping ties. All continuous scores use float32 interpolation, including each baseline. The exported masks use the nearest target cell and exact cutoffs. Curve maxima and recall at a target precision are retrospective bounds. Use the fixed-threshold table for the deployed operating points. The comparison figure shows the highest-supervision 120 by 94 window in each transferred grid. The reference is a vote with ties assigned to ink. The tables score original fine-grid positions rather than the visualization grid.

## Attribution

Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. See [data formats, citations and licenses](https://scrollprize.org/data), [open data](https://scrollprize.org/data_browser) and [label construction](https://scrollprize.org/data_datasets). Inputs from [9B](https://scrollprize.org/data_browser/PHerc0009B), [139](https://scrollprize.org/data_browser/PHerc0139), [500 P2](https://scrollprize.org/data_browser/PHerc0500P2), [814](https://scrollprize.org/data_browser/PHerc0814) and [841](https://scrollprize.org/data_browser/PHerc0841) are identified by object, volume, segment and path in [inputs.json](inputs.json).

The project uses public Vesuvius canonical and MRG scores, Reader v3 and Reader v4 by Domenico Russo, Argus v3 by Louis Conte Roy, and the Ink9um release. Prior work includes [high-to-low-resolution transfer on PHerc. 211](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) and [dense supervision for ink detection](https://github.com/DomRusso2/ink9um-dense). The contribution here is the release of the mapped vote counts, mixed-split handling, physically separated proposals and cross-object evaluation of a lightweight ranker. 

The archive files remain upstream. Modifications include geometric projection, resampling, filtering, class assignment, aggregation and cropping. Data, trained coefficients and figures retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code is MIT. Development, code generation, documentation and analysis used AI assistance.
