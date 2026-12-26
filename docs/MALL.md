# From CSI fingerprints to mall navigation

The long-term goal is an indoor "GPS" that guides people around a shopping mall. This page covers which public data fits that goal, how the models did on it, and what is still missing.

## Summary

- **CSI fingerprints do not suit this goal.** They mark a spot, not an area. Models recognised a spot 88 % of the time later in the same recording and failed half a metre away, and fingerprints 3 cm apart were already mostly unrelated. Most phones do not give apps CSI anyway.
- **Ordinary phone signals do, in a building that has beacons and a fresh survey.** In a typical one of 33 malls, half of the positions on held-out walks were within 3.7 m, the floor was right 99.5 % of the time, and the direction to a shop 89 % of the time.
- **Android's limit on Wi-Fi scanning costs little:** 0.7 m in the mean error. Beacons alone, all that an iPhone gives an app, cost 4.5 m on average, but little in malls with many beacons.
- **The survey matters more than the method.** Half as many survey walks cost 1.9 m. The choice of model, steps with the floor plan, and the magnetic field are each worth 0.3 to 0.6 m.
- **A survey ages.** Within a month the error hardly changed. After three months or more it rose by 3.4 m in the typical mall, and two malls failed where much of the Wi-Fi had changed.
- **The usual test flatters.** Held-out walks are often minutes away from a survey walk. This is worth 1.4 m even on ground that was covered at other times too.

To try this on your own recordings, see [the tool's page](TOOL.md).

## Datasets

| Dataset | What it has | Used here |
| --- | --- | --- |
| [Indoor Location Competition 2.0, sample](https://github.com/location-competition/indoor-location-competition-20) (MIT licence) | Two malls in Hangzhou, 14 floors, 1,095 walks, Wi-Fi, iBeacon, motion sensors, floor plans with shop names | Yes, main test |
| [UJIIndoorLoc](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) | Wi-Fi scans in three university buildings; test part four months later. Read from a [copy on GitHub](https://github.com/ryanmclark/Localization_via_WiFi_Fingerprinting) | Yes |
| [CSUIndoorLoc-CSI-RSSI](https://github.com/EPIC-CSU/csi-rssi-dataset-indoor-nav) | CSI at 180 corridor locations, with test recordings made about half a metre from them | Yes |
| [OpenCSI](https://figshare.com/articles/dataset/openCSI/19596379) | LTE CSI every centimetre along eight lines, recorded by a robot | Yes |
| [Indoor Location Competition 2.0, full](https://www.microsoft.com/en-us/research/publication/indoor-location-competition-2-0-dataset/) | About 60 GB. The best of 1,170 teams [reached 1.50 m](https://www-users.cse.umn.edu/~fengqian/paper/localization_competition_mobicom23.pdf) under the competition's rules, which are not the ones used here | Next; needs a Kaggle account |
| [MLoc](https://mloc.umn.edu/), sample | One floor of a third mall: 79 walks from 2020 in the same file format, from [the project's repository](https://github.com/kumius/MLoc) | Yes |
| MLoc, full | [37 malls](https://feng-qian.github.io/paper/mloc_mobicom22.pdf), of which 36 have recordings; about 40 GB unpacked. It contains the two Hangzhou malls above | Yes |

## How positioning is tested

`src/mall_positioning.py`. Every mall is trained and tested by itself. Whole walks are held out: a random fifth of the walks on each floor. Errors are measured only where the surveyor marked their true position, using signals received up to that moment. All settings are chosen on separate validation walks.

Models:

- `knn`: the most similar survey scans vote on the position.
- `signal`: a Transformer. Each signal is one token made from its access point, strength and age, so a scan can hold any number of signals. Training hides signals at random and shifts their strength.
- `hybrid`: a weighted average of `knn` and `signal`.
- `report`: the report's Transformer configuration over the last five scans. It was clearly the weakest and is no longer run by default.
- `+walk`: adds steps and the floor plan with a particle filter. Step length, and how far the plan is turned from north, are learnt from the training walks.
- `+walk+magnetic`: also compares the magnetic field at every step with a map of it made from the training walks. The filter learns how far each phone reads above or below the map.

Conditions, all on the same test walks:

- **Wi-Fi every 30 s** is Android's limit of [four scans in two minutes](https://developer.android.com/develop/connectivity/wifi/wifi-scan), spread evenly. **First four scans** is its worst case. **Beacons only** is what an iPhone allows.
- **Later visit** trains on the first visits and tests on walks at least a week later. Its control, **first visit again**, holds out a fifth of the first visit's walks on the same floors.
- `src/mall_studies.py` adds tests with k-NN that take one thing away at a time, and one that hides every training walk recorded within half an hour of the test walk.

## 36 malls (MLoc)

Every mall of the MLoc dataset with recordings, each trained and tested by itself (`src/mloc_benchmark.py`): 36 malls, 19,511 walks. Final run of 25 December 2026, commit `4c2e316`. The method was fixed before the run, and the held-out walks were a new random choice. Averages leave out the three malls used for development, so they cover 33 malls. Each mall counts once, and intervals resample malls. Unless a row says otherwise, the method is the hybrid with steps and magnetic field.

### New walks

| Method | Mean error, m [95 % interval] | Median error, typical mall | Within 5 m | Right floor |
| --- | --- | --- | --- | --- |
| k-NN | 6.61 [6.04, 7.22] | 5.59 [5.03, 5.92] | 48 % | 99.3 % |
| k-NN, steps | 5.88 [5.30, 6.50] | 4.77 [4.11, 5.52] | 54 % | 99.5 % |
| k-NN, steps, magnetic field | 5.53 [4.92, 6.17] | 4.29 [3.38, 4.96] | 60 % | 99.5 % |
| Transformer | 6.02 [5.41, 6.66] | 4.90 [4.33, 5.25] | 54 % | 99.2 % |
| Transformer, steps | 5.39 [4.76, 6.04] | 4.19 [3.74, 5.00] | 61 % | 99.5 % |
| Transformer, steps, magnetic field | 5.11 [4.45, 5.82] | 3.68 [3.07, 4.58] | 65 % | 99.5 % |
| Hybrid | 5.78 [5.20, 6.40] | 4.63 [4.19, 5.12] | 56 % | 99.2 % |
| Hybrid, steps | 5.28 [4.66, 5.93] | 4.05 [3.65, 4.95] | 62 % | 99.5 % |
| Hybrid, steps, magnetic field | 4.97 [4.32, 5.71] | 3.65 [3.13, 4.26] | 65 % | 99.5 % |

The best mall has a median error of 1.6 m and the worst 8.8 m. In a typical mall, 90 % of the positions are within 9.5 m.

### What phones allow, and a later visit

| Condition | Malls | Mean error, m [95 % interval] | Median error, typical mall | Middle 80 % of malls | Right floor | Points scored |
| --- | --- | --- | --- | --- | --- | --- |
| New walks | 33 | 4.97 [4.32, 5.71] | 3.65 | 2.23 to 6.16 | 99.5 % | 83 % |
| Wi-Fi every 30 s | 33 | 5.63 [4.75, 6.64] | 3.74 | 2.37 to 7.55 | 98.4 % | 83 % |
| First four Wi-Fi scans | 33 | 5.76 [4.81, 6.87] | 3.84 | 2.37 to 7.14 | 98.8 % | 83 % |
| Beacons only | 33 | 9.49 [7.41, 11.75] | 5.31 | 2.59 to 16.33 | 94.4 % | 73 % |
| First visit again (control) | 10 | 4.21 [3.14, 5.41] | 2.86 | 1.72 to 5.62 | 100.0 % | 84 % |
| Later visit | 10 | 9.32 [5.04, 15.46] | 4.89 | 2.65 to 14.40 | 97.9 % | 86 % |
| Later visit, Wi-Fi every 30 s | 10 | 7.07 [4.94, 9.50] | 4.79 | 2.89 to 8.87 | 97.5 % | 85 % |

Malls with more beacons have lower errors on new walks (rank correlation −0.60 [−0.79, −0.33]). Without Wi-Fi the number of beacons decides: the typical median is 14.3 m in malls where phones hear fewer than 3 beacons per scan, 4.4 m with 3 to 8, and 3.5 m above 8.

### What the accuracy depends on

| What changes | Change in mean error, m [95 % interval] |
| --- | --- |
| A quarter of the survey walks | +5.05 [+4.31, +5.90] |
| Half of the survey walks | +1.87 [+1.56, +2.21] |
| No survey walk from the same half hour, on ground covered at other times | +1.43 [+1.05, +1.88] |
| Beacons only, no Wi-Fi | +4.53 [+2.93, +6.35] |
| No beacons, if Wi-Fi is every 30 s | +0.76 [+0.35, +1.17] |
| Wi-Fi every 30 s | +0.66 [+0.39, +0.96] |
| No beacons | +0.31 [+0.10, +0.58] |
| k-NN instead of the hybrid | +0.56 [+0.29, +0.82] |
| No steps and no floor plan | +0.49 [+0.38, +0.61] |
| No magnetic field | +0.31 [+0.13, +0.44] |
| No floor plan | −0.01 [−0.07, +0.04] |

- **The survey matters most** while Wi-Fi is available. Half as many survey walks made every mall worse.
- **Walks from the same half hour flatter the result.** Without them the mean error is 15.9 m, against 6.9 m with a survey of the same size from any time. Half of the test points had not been passed within 3 m at another time. The table gives the difference on the other half.
- **The floor plan does not improve the position.** It is needed for directions.
- **The magnetic field helps a little** in 31 of 33 malls. If only the first position is given and steps must do the rest, it lowers the mean error from 9.2 to 7.7 m.

### The error grows with the age of the survey

All 12 malls with a later visit, two of them development malls:

| Days since the survey | Walks | First visit again, median | Later visit, median | Strong Wi-Fi still known |
| --- | --- | --- | --- | --- |
| 9 | 34 | 5.87 m | 5.16 m | 99 % |
| 10 | 67 | 3.98 m | 4.59 m | 95 % |
| 11 | 75 | 5.59 m | 6.87 m | 96 % |
| 13 | 56 | 4.68 m | 3.16 m | 97 % |
| 24 | 23 | 2.42 m | 2.75 m | 91 % |
| 100 | 94 | 3.61 m | 4.62 m | 54 % |
| 109 | 409 | 1.54 m | 1.80 m | 100 % |
| 139 | 17 | 3.52 m | 6.95 m | 92 % |
| 140 | 89 | 2.91 m | 4.10 m | 81 % |
| 178 | 15 | 1.74 m | 5.94 m | 82 % |
| 182 | 34 | 2.45 m | 12.32 m | 25 % |
| 341 | 12 | 2.81 m | 33.17 m | 47 % |

Within a month the median error rose by 0.3 m in the typical mall, after three months or more by 3.4 m. The rank correlation between the days passed and the rise is 0.77 [0.24, 0.98]. The rise also goes with the share of strong access points that the survey still knows (−0.76 [−0.92, −0.24]). In the two malls that failed, much of the Wi-Fi had changed. This was noticed in the results and not planned as a test, and it rests on 12 malls. `mloc_benchmark.py explain` repeats the calculation.

### Other phones

Only five malls name a second phone. Where both phones were used within days of each other (three malls), the second had median errors of 3.2 to 3.3 m, against 1.6 to 3.9 m for the survey phone. In the other two, the phones were used nine and eleven months apart and the errors were 11.4 and 20.0 m, so the phone cannot be told apart from the time.

## Three malls used for development

The method was designed on validation walks from two malls in Hangzhou and one floor of a third mall, so these numbers show how it behaves, not how well it works elsewhere. They come from a smaller run made before the one above. The test walks are a new random choice. Every cell is median / mean error in metres.

### Conditions

`hybrid+walk+magnetic`:

| | First Hangzhou mall | Second Hangzhou mall | MLoc sample floor |
| --- | --- | --- | --- |
| New walks | 4.4 / 5.9 | 6.8 / 8.9 | 3.3 / 3.5 |
| one Wi-Fi scan every 30 s | 4.3 / 6.3 | 7.4 / 9.5 | 3.4 / 3.8 |
| only the first four Wi-Fi scans | 4.5 / 6.5 | 7.6 / 10.1 | 3.7 / 3.9 |
| beacons only | 6.4 / 8.8 | 16.9 / 22.9 | 3.7 / 4.2 |
| First visit again (control) | 4.0 / 5.2 | – | – |
| Later visit | 4.8 / 5.4 | – | – |
| Later visit, one Wi-Fi scan every 30 s | 5.5 / 5.9 | – | – |
| Second phone | 4.5 / 5.7 | – | – |

A single mall is not a precise measurement. With an earlier choice of test walks, the second mall had a mean error of 8.0 m instead of 8.9 m for `hybrid+walk`.

### Models

New walks, all Wi-Fi scans:

| | First Hangzhou mall | Second Hangzhou mall | MLoc sample floor |
| --- | --- | --- | --- |
| k-NN | 5.8 / 7.2 | 7.7 / 10.8 | 4.4 / 4.7 |
| k-NN, steps | 5.1 / 6.5 | 7.4 / 10.3 | 3.4 / 3.7 |
| k-NN, steps, magnetic field | 4.2 / 6.0 | 6.9 / 10.1 | 3.3 / 3.5 |
| Transformer | 6.1 / 6.7 | 7.9 / 10.1 | 4.5 / 4.7 |
| Transformer, steps | 5.6 / 6.2 | 7.4 / 9.2 | 3.7 / 4.0 |
| Transformer, steps, magnetic field | 5.0 / 5.7 | 7.3 / 9.2 | 3.7 / 3.9 |
| Hybrid | 5.5 / 6.4 | 7.4 / 9.5 | 3.8 / 4.2 |
| Hybrid, steps | 5.3 / 6.0 | 7.0 / 8.9 | 3.1 / 3.6 |
| Hybrid, steps, magnetic field | 4.4 / 5.9 | 6.8 / 8.9 | 3.3 / 3.5 |

### What the magnetic field adds

Change in mean error of the hybrid with steps, with 95 % intervals from resampling walks. Negative is better:

| | First Hangzhou mall | Second Hangzhou mall | MLoc sample floor |
| --- | --- | --- | --- |
| New walks | −0.1 [−0.6, +0.5] | 0.0 [−0.4, +0.4] | 0.0 [−0.2, +0.2] |
| one Wi-Fi scan every 30 s | −0.4 [−1.1, +0.4] | −0.4 [−1.2, +0.4] | 0.0 [−0.3, +0.2] |
| only the first four Wi-Fi scans | −0.2 [−0.9, +0.6] | −0.3 [−1.1, +0.4] | −0.2 [−0.4, +0.1] |
| beacons only | 0.0 [−0.8, +0.7] | −0.4 [−1.7, +0.8] | −0.1 [−0.4, +0.1] |
| First visit again (control) | −0.7 [−1.0, −0.5] | – | – |
| Later visit | −0.4 [−0.8, 0.0] | – | – |
| Later visit, one Wi-Fi scan every 30 s | −0.4 [−0.9, +0.1] | – | – |
| Second phone | −0.3 [−0.9, +0.2] | – | – |

Three malls were too few to settle this: most intervals include zero. Over 33 malls the gain is small but clear ([above](#what-the-accuracy-depends-on)). In the first mall the typical error fell (median 5.3 to 4.4 m) while the worst tenth grew (90 % of errors within 12.4 instead of 10.0 m), so the filter sometimes settles on a wrong place with a similar field. The field clearly helps when little else is left: if only the first position is given and steps must do the rest, it lowers the mean error by 3.0 m [1.9, 4.0], 1.2 m [0.3, 2.1] and 2.0 m [0.5, 3.7] in the three malls.

### What the accuracy depends on, in detail

k-NN with steps, floor plan and magnetic field. The first two rows are mean errors in metres, and the others are changes against them. Positive is worse:

| | First Hangzhou mall | Second Hangzhou mall | MLoc sample floor |
| --- | --- | --- | --- |
| Full method (mean error) | 6.0 | 10.1 | 3.5 |
| Full method, Wi-Fi every 30 s (mean error) | 6.3 | 10.8 | 3.9 |
| Half of the beacons | +0.2 [0.0, +0.3] | +0.2 [−0.1, +0.7] | +0.3 [+0.1, +0.5] |
| No beacons | +0.2 [0.0, +0.4] | +0.2 [0.0, +0.5] | +0.4 [−0.1, +0.8] |
| Half of the beacons, Wi-Fi every 30 s | +0.4 [0.0, +1.0] | +0.2 [−0.6, +0.9] | +1.1 [+0.4, +2.0] |
| No beacons, Wi-Fi every 30 s | +1.3 [+0.5, +2.3] | +0.4 [−0.4, +1.2] | +1.9 [+0.6, +3.2] |
| Half of the survey walks | +3.0 [+1.5, +4.6] | +3.2 [+1.4, +5.3] | +3.8 [+0.9, +6.4] |
| A quarter of the survey walks | +7.1 [+4.8, +9.5] | +7.3 [+4.5, +10.6] | +5.3 [+1.0, +8.2] |
| No floor plan | +0.2 [−0.1, +0.6] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| First position, then steps | +4.4 [+3.5, +5.4] | +2.9 [+1.7, +4.2] | +6.3 [+3.1, +9.3] |
| First position, then steps and magnetic field | +1.5 [+0.7, +2.3] | +1.8 [+0.8, +2.9] | +4.4 [+1.1, +7.9] |
| Middle of the floor | +52.3 [+48.3, +56.4] | +39.5 [+34.9, +44.6] | +64.7 [+39.8, +91.8] |

- **The survey matters most.** Half as many survey walks cost 3 to 4 m, more than losing every beacon.
- **Beacons matter when Wi-Fi is limited.** With all Wi-Fi scans, removing every beacon costs 0.2 to 0.4 m. With one Wi-Fi scan every 30 s it costs 0.4 to 1.9 m. The second mall has few beacons to lose.
- **The floor plan adds almost nothing** to the position. In two of the malls the settings chosen on validation walks already ignored it. It is still needed for directions.

### Walks from the same half hour

Surveyors cover a floor in one or two sessions, so nearly every test walk has a training walk about a minute away. This table hides all training walks from within 30 minutes of the test walk. The control trains on as many walks, picked at random from any time. Mean error in metres:

| Mall | Points | Share | All training walks | As many from any time | Other times only | Difference of the last two |
| --- | --- | --- | --- | --- | --- | --- |
| First Hangzhou mall | all | 99 % | 6.1 | 6.6 | 12.6 | +6.0 [+4.0, +8.3] |
| First Hangzhou mall | covered at other times too | 33 % | 4.4 | 4.8 | 6.0 | +1.2 [+0.2, +2.2] |
| Second Hangzhou mall | all | 100 % | 10.0 | 12.2 | 14.2 | +2.0 [+0.4, +3.7] |
| Second Hangzhou mall | covered at other times too | 35 % | 6.9 | 7.2 | 8.6 | +1.3 [+0.1, +2.9] |
| MLoc sample floor | all | 100 % | 3.5 | 4.1 | 9.3 | +5.2 [+1.7, +7.8] |
| MLoc sample floor | covered at other times too | 46 % | 3.3 | 3.4 | 4.7 | +1.3 [+0.1, +3.5] |

Most of the loss comes from corridors that nobody walked at another time. On ground that was covered at other times too, the same session still helps. Results on new walks therefore describe a building that has just been surveyed.

## Do the directions come out right?

`src/mall_navigation.py`. From each test waypoint, the route to up to five shops on every floor is planned twice: from the true position and from the estimated one. A direction is right if the first 8 m of the two routes differ by less than 45°. Routes under about 20 m are left out. Hybrid with steps and magnetic field, in the malls whose plans name shops:

| Condition | Malls | Right, on the right floor | Right, wrong floors counted as wrong |
| --- | --- | --- | --- |
| New walks | 31 | 89 % [86, 91] | 88 % [86, 90] |
| Wi-Fi every 30 s | 31 | 88 % [85, 90] | 86 % [84, 89] |
| Beacons only | 31 | 81 % [77, 85] | 77 % [71, 82] |
| First visit again (control) | 8 | 91 % [87, 95] | 91 % [87, 95] |
| Later visit | 8 | 81 % [66, 91] | 81 % [65, 90] |
| From a random surveyed place | 31 | 39 % [37, 41] | 39 % [37, 41] |

Position error decides it: 98 % are right within 3 m, 92 % at 3–6 m, 72 % at 6–10 m and 63 % beyond. Shop doors are not marked on the plans, so routes end beside the shop.

## Months later, mostly different phones (UJIIndoorLoc)

`src/uji_benchmark.py`. The official test part was recorded three to four months after training. Nine of its eleven phones do not appear in training; they made 64 % of its scans. There are no motion sensors, so no step tracking. Training used 25 epochs.

| Model | Mean error, m [95 % interval] | Median error, m | Right building and floor |
| --- | --- | --- | --- |
| knn | 7.31 [6.82, 7.83] | 5.18 | 94.1 % |
| rf | 10.69 [10.05, 11.38] | 7.71 | 90.9 % |
| report | 10.13 [9.70, 10.60] | 8.60 | 94.0 % |
| signal | 7.68 [7.30, 8.07] | 6.28 | 96.3 % |
| hybrid | 6.91 [6.53, 7.32] | 5.20 | 96.3 % |

## Why not CSI?

A CSI fingerprint identifies a spot, not an area. Two public datasets show it, and it explains the Qiang result in [RESULTS.md](RESULTS.md#locating-points-left-out-of-training), where models could not place points left out of training.

### The same spot, or half a metre away (CSUIndoorLoc)

Each of 180 corridor locations has a reference recording of about five minutes. The dataset's test recordings were made a few minutes later, a median of 0.5 from the reference points in the dataset's coordinates. If those are metres, that is half a metre, nearly as far as the next reference point (0.6). All models were trained on the reference recordings and given two tests:

- **Same spot:** 300 packets from the last tenth of each reference recording. Training used the first 80 %. The receiver, a Raspberry Pi, did not move in between.
- **Moved:** the dataset's test recordings, scored against where each test point really was.

| Model | Same spot: right location | Moved: right location | Moved: mean error |
| --- | --- | --- | --- |
| k-NN | 88.3 % | 2.9 % | 29.9 |
| SVM | 87.9 % | 2.3 % | 29.8 |
| Random Forest | 81.7 % | 2.1 % | 29.8 |
| Report's Transformer (12 epochs) | 59.3 % | 1.8 % | 29.1 |
| One fixed answer | – | – | 23.2 |
| Random guess | 0.6 % | 0.6 % | 31.3 |

While the receiver stays in place, the fingerprint lasts for the few minutes of a recording. Whether it would return to the same fingerprint after leaving was not tested. Half a metre away nothing is left of it: k-NN's answers were at the right access point 23 % of the time, where chance is about 20 %.

An earlier version of this page blamed the minutes between the recordings. That was wrong. The test points had moved.

The dataset's authors [describe the same sensitivity](https://arxiv.org/abs/2205.08068). Their own system adds phase and chooses only among the reference points of the connected access point; it was not reproduced here. This test uses this project's own reading of the raw captures.

### How quickly a fingerprint changes with distance (OpenCSI)

A robot recorded LTE signals at 2.13 GHz, a wavelength of 14 cm, every centimetre along eight lines. `csi_extra_datasets.py coherence` correlates the fingerprints of points a given distance apart on the same line:

| Distance | In wavelengths | Correlation |
| --- | --- | --- |
| 1 cm | 0.07 | 0.86 |
| 2 cm | 0.14 | 0.58 |
| 3 cm | 0.21 | 0.30 |
| 5 cm | 0.36 | 0.11 |
| 9 cm | 0.64 | 0.50 |
| 13 cm | 0.92 | 0.06 |
| 17 cm | 1.21 | 0.24 |
| 30 cm | 2.13 | 0.03 |
| 50 cm | 3.55 | 0.01 |

Two fingerprints 3 cm apart, a fifth of a wavelength, are already mostly unrelated. The correlation then dips and recovers about every half wavelength. The textbook model of fading among scattered reflections predicts this shape, with its first zero at 0.38 wavelengths ([summary](https://its.ntia.gov/publications/download/Johnk_LMV_URSI2024.pdf), citing Parsons). Neighbouring points were recorded seconds apart, but a ripple tied to the wavelength can only come from distance. At Wi-Fi's 5 GHz the wavelength is 6 cm, so the same loss would take about 1 cm.

Training on points a set distance apart and testing midway between them gives the same picture. Settings were chosen on other midway points, at least one spacing from any test point. Mean error in metres, in a 5.1 × 3.5 m area:

| Distance between training points | Constant answer | k-NN | Report's Transformer |
| --- | --- | --- | --- |
| 2 cm | 1.74 [1.70, 1.78] | 0.52 [0.47, 0.56] | 0.60 [0.58, 0.63] |
| 5 cm | 1.75 [1.68, 1.81] | 1.48 [1.41, 1.55] | 1.39 [1.31, 1.47] |
| 10 cm | 1.77 [1.68, 1.86] | 1.69 [1.59, 1.79] | 1.76 [1.63, 1.88] |
| 20 cm | 1.81 [1.68, 1.95] | 1.77 [1.62, 1.93] | 1.70 [1.53, 1.86] |
| 50 cm | 1.72 [1.53, 1.91] | 1.64 [1.45, 1.86] | 1.92 [1.64, 2.21] |
| 100 cm | 1.86 [1.56, 2.12] | 1.84 [1.58, 2.09] | 2.24 [1.90, 2.57] |
| a whole line left out (50 cm gap) | 1.84 [1.68, 2.00] | 1.74 [1.55, 1.94] | 1.48 [1.25, 1.71] |

At 2 cm both methods work. From 10 cm on, neither is much better than a constant answer. These tests use amplitudes only, from one LTE base station.

### What this means

- Survey points are tens of centimetres to metres apart, so a model can recognise the surveyed spots but cannot place anything between them.
- A phone in a hand never returns to the same centimetre.
- At a fixed spot, fingerprints also drift over hours as people move about. [Hoang et al.](https://arxiv.org/abs/2005.06394) measured a correlation of about 80 % for several hours and 40 % after five. The tests here cover minutes only.
- CSI systems that do reach new places combine many antennas, for example four at each of four access points in [Müller et al.](https://arxiv.org/abs/2606.18150), not one link's amplitudes.

## Demo

`demo/index.html` replays held-out walks in the second mall and gives live directions to any named shop, across floors.

```bat
python src\mall_data.py --data-dir indoor-location-competition-20 --out data\mall.pkl
python src\mall_positioning.py --cache data\mall.pkl --out-dir runs\mall
python src\mall_navigation.py evaluate --cache data\mall.pkl --results runs\mall
python src\mall_navigation.py route --cache data\mall.pkl --floor F1 --x 100 --y 90 --shop nike
python src\mall_navigation.py demo --cache data\mall.pkl --results runs\mall
python -m http.server --directory demo
```

The third mall, after unzipping `downloads/sample.zip` from the MLoc repository:

```bat
python src\mall_data.py --data-dir mloc_sample --out data\mloc.pkl
python src\mall_positioning.py --cache data\mloc.pkl --out-dir runs\mloc --sites 5d2709d903f801723c32c70f --splits new-walk
```

### All malls

`src/mloc_benchmark.py` repeats the test in every MLoc mall ([results](#36-malls-mloc)). The dataset is linked as "All 40GB dataset (8GB compressed)" on [the project page](https://kumius.github.io/MLoc/). The page states no licence, so do not share the files. The zip is read directly and does not need unpacking.

```bat
python src\mloc_benchmark.py inventory --data MLoc.zip --out-dir runs\mloc36
python src\mloc_benchmark.py run --data MLoc.zip --out-dir runs\mloc36
python src\mloc_benchmark.py explain --data MLoc.zip --out-dir runs\mloc36
python src\paper_figures.py --results runs\mloc36
```

- `inventory` takes a few minutes and shows how many malls, visits and kinds of phone there are. The dataset leaves out phone models, so phones are told apart by the names of their motion sensors. Different models can share those names.
- `run` trains and tests each mall by itself under every condition above, where a mall allows it, and adds the tests of `src/mall_studies.py`. Another phone is tested only where the recordings name their phone. Malls with other phones come first. `--keep-cache` keeps a compact copy of each mall (about 2 GB in all) for later questions. Finished malls are kept, so an interrupted run can be repeated with the same command.
- `explain` looks at the malls with a later visit or another phone: had training covered the ground, are the signals still the known ones, and do the errors on a floor share one direction? It also compares the rise of the error with the age of the survey.
- `paper_figures.py` draws the paper's figures into `runs\mloc36\figures`.
- `summary.md` covers all malls. `summary_selected.md` leaves out the three malls the method was developed on. Each mall counts once, and intervals resample malls.
- The Random Forest and the report's Transformer are left out: they were clearly worse in earlier runs. Add them with `--models`.

One recording in the first mall's data is an exact copy of another and is used once.

The other datasets:

```bat
python src\uji_benchmark.py --data-dir UJI\data --out-dir runs\uji
python src\csi_extra_datasets.py prepare-csu --data-dir csi-rssi-dataset-indoor-nav --out runs\csu\moved.npz
python src\csi_extra_datasets.py prepare-csu --data-dir csi-rssi-dataset-indoor-nav --out runs\csu\same_spot.npz --test same-spot
python src\matched_benchmark.py --processed runs\csu\moved.npz --out-dir runs\csu_moved --models knn rf transformer svm --seeds 0 --epochs 12 --rf-trees 100
python src\matched_benchmark.py --processed runs\csu\same_spot.npz --out-dir runs\csu_same_spot --models knn rf transformer svm --seeds 0 --epochs 12 --rf-trees 100
python src\csi_extra_datasets.py coherence --data data.h5 --out-dir runs\opencsi
python src\csi_extra_datasets.py spacing --data data.h5 --out-dir runs\opencsi --epochs 25 --lines
```

## Limits

- New walks share days, phone and usually route with the survey, and are often minutes away from it. The later visit is the more realistic test.
- The malls had beacons installed for a positioning system. Other buildings may have none.
- Paid testers held the phone in front of them and followed planned routes. A phone in a pocket has not been tested.
- Few phones that are known to be different have been tested, and two of the five tests also differ by many months.
- One training seed. Results for a single mall also depend on which walks are held out.
- Every building must be surveyed before this works, and the floor is assumed to stay the same during a walk. Step detection looks up to one second ahead.
- iPhones [do not let ordinary apps scan for Wi-Fi](https://developer.apple.com/documentation/technotes/tn3111-ios-wifi-api-overview), so an iPhone version needs beacons.

## Next steps

1. Notice when the Wi-Fi has changed, and trust it less. On the later visits, using fewer Wi-Fi scans made the worst mall much better.
2. Keep a survey fresh from the walks of ordinary users.
3. Test more phones, and phones in pockets and bags.
4. Follow people between floors, for example with the pressure sensor that many phones have.
5. Survey a local building with an Android phone, twice, some months apart.
