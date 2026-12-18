# Vesuvius Ink Transfer

A CPU pipeline for transferring ink supervision between CT resolutions and ranking candidate strokes on 8–9 µm papyri. It keeps unlabeled regions distinct from labeled background, preserves validation flags and rejects physical overlap between new proposals and previously mapped supervision.

**Start with the [four-surface comparison](figures/comparison.png), [data card](DATA.md) or [reproduction instructions](REPRODUCE.md).** All images below show assessed areas. This project makes no transcription or priority claim.

![Four assessed surfaces showing original annotations, Argus v3, uniform and learned combinations, and review mask errors](figures/comparison.png)

## What the data add

- **14 transferred grids on five papyri.** The pipeline mapped 4,283,338 fine-grid observations into nonempty CT support. Of 285,871 cells with six or more observations, 613 mixed validation and other labels. The default training loader excludes those cells.
- **8 experimental grids without an ink-label entry in the catalog snapshot.** On PHerc. 139 and 814, two separate scans suggested 2,289,601 ink positions and 4,174,350 background positions. We screened 46 surface pairs and processed eight. Each proposed point cleared a 250 µm exclusion zone around the mapped reference labels and earlier selected surfaces on its papyrus. These are model estimates. Nearby pixels are correlated.
- **A learned ranking rule.** Four PHerc. 814 surfaces supplied 224,648 examples to estimate how well each input distinguished the two proposed classes. The ranker then scored four different surfaces on PHerc. 841 and 9B. Only the four coefficients are needed for deployment.

## Measured results

The [ranking table](results/curves.csv) compares scores at the same 1,607,531 supervised reference positions, including 382,968 marked ink. Higher average precision means a method tends to place more labeled ink near the top of the ranked list.

| Input or rule | Average precision | Validation subset |
| --- | ---: | ---: |
| Argus v3 | 81.26% | 78.50% |
| Four-model mean | 81.10% | 78.53% |
| PHerc. 814 weights | **81.79%** | **79.07%** |

The gain over an equal mean is 0.69 percentage points overall and 0.53 points over Argus. The advantage varies by surface. The weighted score ranks below the mean on segment 20260220213127 and below Argus on 20260220214732. Peak pooled F1 is 74.30% for the weighted rule and 74.38% for Argus. The ranker is most useful for prioritizing review.

In a [sensitivity analysis](results/sensitivity.csv), leaving out each surface in turn preserved a pooled advantage over Argus of 0.26 to 0.80 percentage points. Taking each physical object separately also favored the weighted score. Two test objects remain a small sample.

| Export | Threshold | Precision | Recall | Use |
| --- | ---: | ---: | ---: | --- |
| Broad | 0.550 | 74.77% | 73.41% | See more of each stroke |
| Review | 0.780 | 91.39% | 38.48% | Prioritize likely ink |
| Strict | 0.825 | 95.32% | 23.17% | Inspect the strongest marks |

The review mask selected 161,254 positions. Of those, 147,378 agree with ink labels. On the 1,113,527 validation-flagged positions alone it reached 90.04% precision and 34.86% recall. Review precision ranges from 85.95% to 96.08% across the four surfaces. Strict precision ranges from 90.95% to 97.94%. See [all thresholds](results/thresholds.csv).

These are retrospective pixel-level measurements. The four coefficients use only PHerc. 814, though the benchmark informed the choice of rule and thresholds. The upstream models may have seen the evaluation papyri. Labels can include pseudo-labels. No word recognition, independent raw-volume prediction or prize qualification is established by these scores.

## Run the scorer

Python 3.12 and a CPU suffice. The scorer expects four matching, single-channel uint8 images from one 8× downsampled segment, in the same orientation, scale and crop. A larger value must mean stronger ink evidence. All four images are required.

```sh
python -m pip install -r requirements.txt
python verify.py
python -m unittest -v test_pipeline
python ranker.py --reader-v3 reader-v3.jpg --ink9um ink9um.jpg --argus-v3 argus-v3.jpg --reader-v4 reader-v4.jpg --out ink-output
```

The command writes a continuous 16-bit TIFF, three nested masks, the per-pixel range of the four inputs and the exact weights and thresholds. Scores are rankings. A score of 0.78 has no direct probability interpretation. An existing nonempty output folder is refused.

## Why use geometry?

An affine fit is competitive for two renderings of a single surface. On five PHerc. 139 surfaces with original 9.362 µm labels, returning the fine-grid labels to the original frame gave 92.37% ink F1 with resizing, 95.12% with translation, **95.51% with an affine fit** and 95.17% with the mesh. These are round trips of related annotations. The geometric method also supplies physical exclusion distances, residuals and checks for gaps or broken cells. Its value here is controlling which locations enter training.

## Credits and terms

Built from [Vesuvius Challenge open data](https://scrollprize.org/data) and the public outputs of Reader v3, Ink9um, Argus v3 and Reader v4. [Sources and licensing](DATA.md#attribution) describe the inputs, prior work and modifications. Original software is under the [MIT license](LICENSE). Derived data, weights and figures are under [CC BY-NC 4.0](DATA-LICENSE.txt).
