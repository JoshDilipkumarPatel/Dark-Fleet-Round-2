# Dark Fleet

**ML Challenge · Round 2** &nbsp; / &nbsp; Team Mr.NoT_AGENT &nbsp; / &nbsp; **5th place** &nbsp; / &nbsp; **Best macro-F1 0.4361**

[**Read the V4 notebook**](Dark_Fleet_v4.ipynb) &nbsp; · &nbsp; [Open in Google Colab](https://colab.research.google.com/github/JoshDilipkumarPatel/Dark-Fleet-Round-2/blob/main/Dark_Fleet_v4.ipynb) &nbsp; · &nbsp; [Reproduce the upload](#reproduce-the-upload)

We classified **15,000 ships** into **18 behaviours** using Automatic Identification System (AIS) tracks. The training labels came from noisy field reports in the Arabian Sea. All test ships sailed in the Bay of Bengal.

## What changed between seas?

A slow ship can be waiting at anchor, drifting after a breakdown or receiving assistance. A nearby vessel and a change in course help distinguish those cases. The frequency of similar encounters across the fleet gave us another clue.

| Detected motion pattern | Arabian Sea · 25,000 ships | Bay of Bengal · 40,000 ships | Change in rate |
|:--|--:|--:|--:|
| Towing | 14 | 126 | **5.63×** |
| Failure or slow drift | 237 | 824 | **2.17×** |

These counts measure track patterns. The Bay labels were hidden. We used the change in pattern frequencies to estimate how many ships to assign to each behaviour, then ranked ships within ambiguous groups. This adjustment produced the largest improvement between uploads.

## Public leaderboard

| Version | Main change | Macro-F1 | Gain |
|:--|:--|--:|--:|
| V1 | Track patterns, encounter matching and class allocation | 0.4119 | — |
| V2 | Bay fleet estimates and sequence-based ranking | 0.4307 | **+0.0188** |
| V3 | Licence checks and revised counts for slow ships | 0.4355 | +0.0048 |
| **V4** | **Fishing estimates and projected rescue encounters** | **0.4361** | **+0.0006** |

The scores come from the competition uploads. The notebook rebuilds each stage using only the supplied competition data.

## How the model works

1. **Reconstruct each track.** Remove duplicate pings and measure speed, turns, alignment with currents, reporting gaps, draught and changes in vessel dimensions. Join registry history, fishing licences, port calls, sector boundaries and protected zones.
2. **Match encounters.** Search for pairs of vessels that are close in space and time. Use reciprocal matches, motion and fishing gear to distinguish possible fuel and catch transfers.
3. **Allocate predictions for macro-F1.** Estimate class probabilities from the distribution of training reports within each pattern. Choose class counts to maximize an approximation of macro-F1, then round the allocations while preserving group sizes.
4. **Rank uncertain ships.** Combine Extra Trees with logistic regression on track summaries and fixed convolution features from 12 channels sampled at 48 points per voyage. For the Bay estimates, pool the 25,000 unlabelled ships with the 15,000 test ships.
5. **Check the hard cases.** Compare licence intervals with past port calls, simulate plausible fishing and drift frequencies, and project possible support vessels toward ships in distress. V4 changed 356 of V3’s predictions.

## Validation

| Arabian Sea development split | Ships evaluated | V1 macro-F1 |
|:--|--:|--:|
| Five contiguous blocks by start time | 25,000 | 0.3917 |
| Five contiguous blocks by mean latitude | 25,000 | 0.3891 |
| Latest fifth, excluding 593 overlapping training voyages | 5,000 | 0.4009 |

We used the original noisy reports for scoring. Unsupervised grouping and encounter searches used all tracks in each sea. We also reweighted held-out examples to simulate changes in the frequency of each behaviour. In simulations with more longlining, V4’s fishing adjustment lost ground on both time and latitude blocks.

The main uncertainty is whether a behaviour produces a recognizable pattern equally often in both seas. The towing estimate is particularly sensitive to the 14 training examples.

## Reproduce the upload

**In Google Colab** open the [notebook](https://colab.research.google.com/github/JoshDilipkumarPatel/Dark-Fleet-Round-2/blob/main/Dark_Fleet_v4.ipynb), choose a CPU runtime, run all cells and upload the original competition ZIP when prompted. The notebook installs its dependencies in an isolated environment.

**Locally** use a Python 3.12 Jupyter kernel and install the versions used for the reference run.

```sh
python -m pip install numpy==2.5.1 scipy==1.16.3 pyarrow==25.0.1 scikit-learn==1.7.2 pandas==3.0.2 matplotlib==3.9.0
```

Place the original `dark-fleet-round2.zip` or the extracted `dark-fleet-round2/` folder beside the notebook. Run all cells in order. Set `RUN_DIAGNOSTICS = True` to repeat the optional pairwise comparisons and simulated shifts.

The final cell checks the `id,label` header, test ID order, 15,000 unique ships and all 18 labels. It compares the rebuilt `submission_dark_fleet_v4.csv` with the archived upload using SHA-256.

```text
cee357dbe4a3950d720f8ad3e7b467421efeb8a1f4c5cd00127af366adc6d0da
```

The competition files and prediction CSVs are excluded from this public repository.
