# Dark Fleet

**5th place** &nbsp; / &nbsp; [Hack4Hack ML Challenge 2026](https://hack4hack.com/hackathons/ml-challenge-qg4o) · Round 2 &nbsp; / &nbsp; Josh Patel · Team Mr.NoT_AGENT &nbsp; / &nbsp; 12 December 2026

We classified 15,000 ships across 18 behaviours using noisy AIS reports from a different sea. Our best public macro-F1 rose from **0.2964 to 0.4361** across 13 uploads. The final leaderboard ranked our team **fifth at 0.4352**.

[**Verified notebook**](https://github.com/JoshDilipkumarPatel/Dark-Fleet-Round-2/blob/main/Dark_Fleet_v4.ipynb) &nbsp; · &nbsp; [Kaggle walkthrough](https://www.kaggle.com/code/joshdilipkumarpatel/dark-fleet-5th-place-in-ais-classification) &nbsp; · &nbsp; [Five-page report (PDF)](https://github.com/JoshDilipkumarPatel/Dark-Fleet-Round-2/releases/download/round-2/Dark_Fleet_Josh_Patel.pdf) &nbsp; · &nbsp; [Run in Colab](https://colab.research.google.com/github/JoshDilipkumarPatel/Dark-Fleet-Round-2/blob/main/Dark_Fleet_v4.ipynb)

[Experiments](#where-we-started) &nbsp; / &nbsp; [Method](#how-the-submitted-model-works) &nbsp; / &nbsp; [Upload scores](#upload-scores) &nbsp; / &nbsp; [Validation](#validation-and-limits) &nbsp; / &nbsp; [Reproduction](#reproduce-the-results)

## How 143 waiting ships changed our approach

One of our early models got much better at identifying anchored ships. Its F1 for anchoring climbed from **0.522 to 0.670**. Then we looked at the mistakes. Of 184 ships reported as waiting for a rendezvous, the model called **143** anchored. F1 for waiting fell from **0.354 to 0.207**.

The two behaviours can look almost identical on an AIS track. Both ships might be nearly stationary for hours. And because the competition averaged F1 across 18 behaviours, a poor result on the smaller class counted just as much as a good result on the larger one.

We split the decision into two questions.

1. **How many ships in this group are likely to be waiting?** We estimated the mix of behaviours from field reports and the frequency of distinctive tracks across the fleet.
2. **Which ships are most likely to be waiting?** We ranked individual vessels using motion, sequence and registry features.

The [Kaggle walkthrough](https://www.kaggle.com/code/joshdilipkumarpatel/dark-fleet-5th-place-in-ais-classification) shows how these decisions interact in a two-class example. The full model applies the same principle across 18 classes.

## Where we started

We had 25,000 labelled ships in the Arabian Sea and no labelled ships in the Bay of Bengal. The challenge brief estimated that roughly one in ten training reports was wrong. The Bay data contained 25,000 unlabelled ships and 15,000 test ships. Each test ID needed exactly one label.

We started with a class-balanced LightGBM model using 12 features, including speed, reporting frequency, vessel type and distance to shore. To test sensitivity to the change of sea, we kept ships connected by encounters in the same fold and perturbed the held-out features to approximate Bay conditions.

| Early experiment | Five encounter-group folds | Simulated Bay shift |
|:--|--:|--:|
| LightGBM with 12 features | 0.3099 | 0.2340 |
| 290 features including motion, encounters and licence checks | 0.3528 | 0.3430 |
| Tree and sequence models with partner information | 0.3824 | 0.3850 |

These are local development scores. The simulated shift changed the measurements available to the model while retaining Arabian Sea labels. It could tell us whether the model was sensitive to those measurements. It could not tell us how common each behaviour would be in the Bay.

### What we learned from larger models

We tried LightGBM, CatBoost, XGBoost and neural networks that read ordered pings. One submitted blend combined **20% LightGBM** with **80% from two runs of a 1D CNN** that also used engineered features. It reached 0.3745 in a local experiment with nested class-bias tuning. The corresponding upload, `submission_final.csv`, scored **0.3640** publicly.

On 5,000 later voyages, we asked how much we could learn from the other ship in an encounter. We excluded unfinished training voyages and removed training ships connected to the holdout through encounters.

| Model on the same 5,000 ships | Macro-F1 |
|:--|--:|
| LightGBM, 80 trees | 0.3275 |
| 150 trees with trajectory geometry and class weighting | 0.3621 |
| Same 150 trees with 25 partner features | **0.3686** |
| Blend selected on an inner split, including a motion model | 0.3617 |

The closest comparison is between the two 150-tree models. Partner information added about **0.0066**. The last row is the model that misclassified 143 waiting ships. In a separate test, thinning the same tracks to approximate the Bay reporting frequency changed 497 of the standalone sequence model’s 5,000 decisions.

We kept the encounter evidence and used sequence information for narrower comparisons. The earlier boosted and neural models were research experiments. The linked notebook starts with V1 and runs the full pipeline through V5.

### Two checks that changed our decisions

**What happens when the registry contradicts the reports?** Of 3,600 registered cargo ships with a cargo or tanker transit report, 1,932 carried the tanker label. We tested an automatic rule that forced predictions to agree with the registry in four types of mismatch. It changed 6,378 of 15,000 labels. Public macro-F1 fell from 0.3741 to 0.3301 and private macro-F1 fell from 0.3827 to 0.3334. We kept the distribution of reported labels within each track pattern.

**Can preprocessing reveal the sea?** An early pipeline put percentile ranks into five bins for features with at most 600 unique values. Mean draught had 320 distinct values in the Arabian Sea and 623 across the Bay. The same feature ended up binned in one sea and continuous in the other. We changed that experiment to bin only designated discrete features. The submitted rankers use percentiles within motion groups.

## How the submitted model works

### 1. Reconstruct tracks and identify encounters

We removed duplicate ship–timestamp pairs and kept each voyage intact across Parquet batches. We measured speed changes, turns, straightness, alignment with currents, draught and AIS dimensions. For the longest reporting gap, we compared the speed implied by displacement with the speed the ship reported.

We searched for vessels that were close in both space and time. For possible transfers, we checked whether two slow ships were each other’s nearest partner. Fishing gear and approach speeds helped distinguish catch transfers from fuel transfers. We also checked changes in registry, port calls, licence dates, sector coverage and proximity to protected zones.

### 2. Estimate class counts before assigning ships

We grouped similar tracks and counted how often each behaviour appeared in the Arabian Sea reports for that group. Keeping a distribution allowed conflicting reports to contribute without treating every one as definitive.

For each class we approximated F1 as twice the expected true positives divided by the sum of expected actual positives and assigned positives. We optimized the average over all 18 classes, then rounded the allocations while preserving each group’s size. Extra Trees ranked ambiguous ships using feature percentiles within the group.

### 3. Account for the change of sea

We pooled all 40,000 Bay tracks for population estimates. The difference was especially clear for two motion patterns.

| Detected pattern | Arabian Sea · 25,000 | Bay of Bengal · 40,000 | Ratio of rates |
|:--|--:|--:|--:|
| Towing | 14 | 126 | **5.63×** |
| Failure or slow drift | 237 | 824 | **2.17×** |

A towing pattern is evidence of a possible assist. Its true label in the Bay was unknown. We assumed the chance of observing a distinctive pattern for a given behaviour was similar across seas. We sampled 6,000 possible fleet mixtures, discarded infeasible combinations and limited the first adjustment to 75% of the proposed change.

For four ambiguous groups we combined three percentile rankings. Logistic regression on 432 fixed convolution features contributed 40%, logistic regression on track summaries contributed 40%, and Extra Trees contributed 20%. The sequence features came from 12 channels sampled at 48 points along each voyage.

**V2 changed 813 predictions.** Of these, 541 moved from anchoring to breakdown, 198 from breakdown to assistance and 74 from anchoring to waiting. Public macro-F1 rose by **0.0188** and private macro-F1 by **0.0151**.

### 4. Revisit the ambiguous cases

**V3 · Licences and port history.** We used port calls to narrow the plausible reference dates for fishing licences. This changed two predictions. We also compared 81 allocations across four groups of slow ships and changed 155 more, favouring decisions that were stable across simulated fleet mixtures.

**V4 · Fishing and rescue.** We estimated how often incidental reports appeared in distinctive groups and adjusted the event rates accordingly. Across 8,000 fishing scenarios, we evaluated the trade-off between longlining and purse seining. We kept the 96 strongest of 276 longlining assignments in one ambiguous group. We also projected short support-vessel tracks up to four hours ahead to check for meetings with vessels in distress.

**V5 · Back to the waiting ships.** V4 assigned all 937 near-port ships to waiting. We modelled how field reports might confuse waiting and anchoring, sampled 9,000 candidate populations and used regularized logistic regression to rank vessels by dimensions, draught, tonnage, port history and registry information. V5 switched 138 ships to anchoring. The other 14,862 predictions stayed fixed.

**V6 · A final comparison.** We returned to V4 and changed 86 offshore predictions from anchoring to breakdown and 86 from breakdown to anchoring. Every class total stayed fixed. This ranking change scored slightly lower on both splits. We retained V4 and V5 as the two results to reproduce.

## Upload scores

| Selected uploads | What changed | Public macro-F1 | Private macro-F1 |
|:--|:--|--:|--:|
| Early blend | LightGBM and a two-seed neural model | 0.3640 | 0.3769 |
| V1 | Track groups, encounters and macro-F1 allocation | 0.4119 | 0.4176 |
| V2 | Bay fleet estimates and within-group ranking | 0.4307 | 0.4327 |
| V3 | Licence dates and allocation for slow vessels | 0.4355 | 0.4331 |
| **V4** | **Fishing and projected rescue encounters** | **0.4361** | **0.4352** |
| V5 | Near-port anchoring | 0.4348 | **0.4361** |
| V6 | Offshore ranking with V4 counts held fixed | 0.4359 | 0.4348 |

The final leaderboard lists Team Mr.NoT_AGENT in **5th place at 0.4352**, matching V4’s private score. V4 had our highest public score. V5 had the highest private score among our individual uploads. The same notebook reproduces both. Scores shown here come from the competition and are used only for reporting.

<details>
<summary>All 13 uploads in chronological order</summary>

| No. | Uploaded (IST) | File | Public | Private |
|--:|:--|:--|--:|--:|
| 1 | 11 Dec 15:12 | `submission.csv` | 0.2964 | 0.3145 |
| 2 | 11 Dec 15:16 | `submission_final.csv` | 0.3640 | 0.3769 |
| 3 | 11 Dec 16:42 | `submission.csv` | 0.3757 | 0.3976 |
| 4 | 12 Dec 01:51 | `submission.csv` | 0.3769 | 0.3938 |
| 5 | 12 Dec 04:32 | `submission (1).csv` | 0.3741 | 0.3827 |
| 6 | 12 Dec 04:52 | `submission_2seed_blend.csv` | 0.3733 | 0.3814 |
| 7 | 12 Dec 04:58 | `submission_uninverted_probe.csv` | 0.3301 | 0.3334 |
| 8 | 12 Dec 05:36 | `submission_dark_fleet.csv` | 0.4119 | 0.4176 |
| 9 | 12 Dec 05:57 | `submission_dark_fleet_v2.csv` | 0.4307 | 0.4327 |
| 10 | 12 Dec 06:14 | `submission_dark_fleet_v3.csv` | 0.4355 | 0.4331 |
| 11 | 12 Dec 06:29 | `submission_dark_fleet_v4.csv` | 0.4361 | 0.4352 |
| 12 | 12 Dec 06:45 | `submission_dark_fleet_v5.csv` | 0.4348 | 0.4361 |
| 13 | 12 Dec 09:04 | `submission_dark_fleet_v6.csv` | 0.4359 | 0.4348 |

</details>

## Validation and limits

We tested V1 on the original Arabian Sea field reports. Each time or latitude block was held out in turn. The forward check excluded 593 training tracks that continued into the holdout period.

| V1 development split | Ships scored | Macro-F1 |
|:--|--:|--:|
| Five blocks by start time | 25,000 | 0.3917 |
| Five blocks by mean latitude | 25,000 | 0.3891 |
| Latest fifth of voyages, with overlap removed | 5,000 | 0.4009 |

Unsupervised grouping and encounter matching used all tracks within a sea. The supervised fitting step used training-fold labels. We used these results during development. Scores from the early experiments used different splits and should be compared within their respective tables.

We stress-tested the later decisions by reweighting held-out reports. Under a large simulated change in fleet composition, V2 gained 0.0107 on time blocks and 0.0111 on latitude blocks. Under a modest change, the changes were −0.0004 and +0.0002. The biggest uncertainty was whether a behaviour produced recognizable evidence equally often in both seas. Only 14 Arabian Sea tracks showed the original towing pattern.

V5 illustrated that uncertainty. Its 138 near-port changes gained **0.0009** privately and lost **0.0013** publicly. By comparison, moving from the early blend to V1 gained **0.0479** publicly. Adapting V1 to the Bay fleet then improved both splits by more than **0.015**.

## Reproduce the results

[**Open the notebook on GitHub**](https://github.com/JoshDilipkumarPatel/Dark-Fleet-Round-2/blob/main/Dark_Fleet_v4.ipynb) &nbsp; · &nbsp; [Run in Google Colab](https://colab.research.google.com/github/JoshDilipkumarPatel/Dark-Fleet-Round-2/blob/main/Dark_Fleet_v4.ipynb)

The notebook embeds all eight Python modules for V1 through V5 and uses only the original competition files. It requires no precomputed predictions or model weights. We assigned no test labels manually.

**On [Kaggle](https://www.kaggle.com/code/joshdilipkumarpatel/dark-fleet-5th-place-in-ais-classification)**, run the charts and allocation example without any input. To run both models, create a private copy, attach the original challenge ZIP or extracted folder as a private input, and run all cells on CPU.

**In Colab**, choose a CPU runtime, run all cells and upload the original ZIP when prompted. The notebook installs its dependencies in an isolated environment.

**Locally**, use a Python 3.12 Jupyter kernel and install the versions used for the reference run.

```sh
python -m pip install numpy==2.5.1 scipy==1.16.3 pyarrow==25.0.1 scikit-learn==1.7.2 pandas==3.0.2 matplotlib==3.9.0
```

Place the original `dark-fleet-round2.zip` or the extracted `dark-fleet-round2/` folder beside the notebook. Run all cells in order. Set `RUN_DIAGNOSTICS = True` for the optional pairwise comparisons and simulated shifts.

The last cell checks the `id,label` header, test ID order, 15,000 unique ships and all 18 classes. It compares the generated CSVs with the archived submissions using SHA-256. Both files are saved in the run directory. Colab also downloads the V4 file automatically.

```text
cee357dbe4a3950d720f8ad3e7b467421efeb8a1f4c5cd00127af366adc6d0da  submission_dark_fleet_v4.csv
c3956d4db119bc077ee68249eaea9597eb98f5e93e8debc2268f3e7da4d2f7fd  submission_dark_fleet_v5.csv
```

Competition data and prediction files are excluded from this public repository.
