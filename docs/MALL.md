# From CSI fingerprints to mall navigation

The long-term goal is an indoor "GPS" that guides people around a shopping mall. This page covers which public data fits that goal, how the models did on it, and what is still missing.

## Summary

- **CSI fingerprints do not suit this goal.** They mark a spot, not an area. Models recognised a spot 88 % of the time later in the same recording and failed half a metre away, and fingerprints 3 cm apart were already mostly unrelated. Most phones do not give apps CSI anyway.
- **Ordinary phone signals do.** In two real malls, Wi-Fi and Bluetooth strength with step tracking placed held-out walks to 5.3 m (median) and the right floor 99 % of the time.
- **The directions were right 85 % of the time** on held-out walks, and 98 % when the position was within 3 m.
- **It holds up in 36 malls.** In a typical mall the median error on new walks was 4.1 m, with the right floor 99.7 % of the time. More Bluetooth beacons meant lower errors.
- **It now works better on a phone that rarely scans for Wi-Fi.** Bluetooth beacons fill the gaps. For a second phone in the first mall, the median error fell from 13.4 m to 5.9 m. The survey phone's error on that visit did not change measurably. This needs a mall with beacons.
- **The report's Transformer was weaker than k-NN.** A new Transformer that reads a scan as a set of signals was 2.3 m better than it. Averaging the new Transformer with k-NN gave the lowest mean error on new walks.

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

## Positioning in the malls

`src/mall_positioning.py`. Whole walks are held out. Errors are measured only where the surveyor marked their true position, using signals received up to that moment. All settings were chosen on separate validation walks.

- `report`: the report's Transformer configuration over the last five scans, with a coordinate output.
- `signal`: a new Transformer. Each signal is one token made from its access point, strength and age, so a scan can hold any number of signals. Training hides signals at random and shifts their strength.
- `hybrid`: a weighted average of `knn` and `signal`.
- `+walk`: adds step tracking and the floor plan with a particle filter.

### New walks, both malls

A random fifth of the walks on every floor. Learning the step length ([see below](#phones-that-limit-wi-fi-scanning)) did not help in these two malls: `hybrid+walk` became 0.13 m [0.02, 0.24] worse. A random forest was tested with the earlier version only. It was much worse than k-NN (8.1 m median with step tracking, against 5.2 m) and has been left out since.

| Method | Median error, m | Mean error, m [95 % interval] | 90 % within, m | Within 5 m | Right floor |
| --- | --- | --- | --- | --- | --- |
| knn | 6.14 | 8.13 [7.36, 8.92] | 16.5 | 40 % | 97.9 % |
| knn+walk | 5.22 | 6.90 [6.15, 7.78] | 13.3 | 48 % | 98.6 % |
| report | 8.40 | 9.90 [9.17, 10.68] | 18.2 | 23 % | 98.4 % |
| report+walk | 8.23 | 9.91 [9.07, 10.88] | 18.2 | 23 % | 98.3 % |
| signal | 6.25 | 7.57 [6.94, 8.26] | 14.4 | 39 % | 98.1 % |
| signal+walk | 5.62 | 6.73 [6.12, 7.40] | 12.1 | 44 % | 99.4 % |
| hybrid | 5.71 | 7.29 [6.63, 7.95] | 14.8 | 43 % | 98.1 % |
| hybrid+walk | 5.29 | 6.46 [5.86, 7.10] | 11.7 | 47 % | 99.4 % |

Paired differences in mean error, with 95 % intervals:

- Step tracking helped: −0.83 m [−1.23, −0.43] for the hybrid.
- With step tracking, the hybrid beat k-NN by 0.45 m [0.13, 0.85] and the report's Transformer by 3.46 m [2.80, 4.18].
- Without it, the new Transformer beat the report's by 2.32 m [1.84, 2.79] and k-NN by 0.56 m [0.06, 1.06].

The first mall was easier (4.8 m median for `hybrid+walk`) than the second (6.6 m), which has fewer walks per floor and far fewer beacons.

### Phones that limit Wi-Fi scanning

[Android limits how often apps can scan](https://developer.android.com/develop/connectivity/wifi/wifi-scan) since version 9. One phone in the first mall made about four scans at the start of a walk and then often none for minutes. An earlier version of this code used Bluetooth only when a Wi-Fi scan arrived, so most of that phone's walk was guesswork from step counting. The current version:

- uses Bluetooth beacons on their own, every two seconds, when Wi-Fi is missing, and trains the models on such scans too;
- counts a step only as part of a run of at least four, so turning or handling the phone while standing is not walking;
- trusts repeated readings less while the person stands still;
- starts from beacons if it must, and starts again at the first Wi-Fi scan.

These changes were designed from what the phone recorded, not from its test errors, and tuned on validation walks from November. A first version made normal phones worse; that showed up in an early test run and was corrected using validation walks.

**Second phone, December walks in the first mall.** Same waypoints for both versions, `hybrid+walk`:

| Phone | Walks | Before: median / mean, m | Now: median / mean, m | Change in mean [95 % interval] |
| --- | --- | --- | --- | --- |
| Second phone | 11 | 13.39 / 16.02 | 5.85 / 6.85 | −9.17 [−14.63, −4.59] |
| Survey phone | 48 | 4.21 / 5.18 | 4.44 / 5.12 | −0.06 [−0.39, +0.30] |

Three more walks from the second phone had no Wi-Fi scan at all and could not be placed before. With them, its median is 5.91 m. Its right-floor rate fell from 97 % to 90 % on the same waypoints: beacons seem to say less about the floor. Why has not been checked; hearing them through open atriums is one possibility.

On new walks in both malls the mean error rose by 0.20 m [0.00, 0.41], so normal phones may pay a small price.

**Simulated limit.** The new-walk test with only the first four Wi-Fi scans of each walk. Median / mean error in metres.

Both malls:

| Method | All Wi-Fi scans | Four scans, beacons used | Four scans, beacons ignored |
| --- | --- | --- | --- |
| knn+walk | 5.22 / 6.90 | 6.25 / 8.01 | 7.06 / 8.87 |
| report+walk | 8.23 / 9.91 | 9.20 / 10.66 | 10.53 / 12.05 |
| signal+walk | 5.62 / 6.73 | 6.73 / 7.76 | 7.65 / 8.78 |
| hybrid+walk | 5.29 / 6.46 | 5.94 / 7.26 | 6.66 / 8.28 |

A third mall (MLoc sample, 16 test walks on one floor):

| Method | All Wi-Fi scans | Four scans, beacons used | Four scans, beacons ignored |
| --- | --- | --- | --- |
| knn+walk | 3.49 / 4.14 | 3.28 / 4.02 | 9.52 / 10.22 |
| report+walk | 7.92 / 8.61 | 6.99 / 8.23 | 9.66 / 10.45 |
| signal+walk | 4.21 / 4.81 | 4.54 / 4.99 | 8.06 / 9.10 |
| hybrid+walk | 4.01 / 4.52 | 4.39 / 4.80 | 8.49 / 9.43 |

Here beacons lower the mean error of `hybrid+walk` by 4.6 m [2.6, 6.7], and four scans with beacons are about as good as all Wi-Fi scans (0.3 m worse [−0.1, 0.6]).

**Correction.** An earlier version of this page gave a gain of 15.6 m in the third mall. It was too large. The filter assumed that every step covers 0.65 m; in the third mall it is 0.43 m, so tracking without beacons overshot badly. Step length is now learnt from the training walks, and the case without beacons gets its own filter settings. The other tables for these malls use it too, apart from the column marked “Before”. The 36-mall tables do not yet.

In the first two malls the step length was nearly right (0.60 and 0.63 m), and the gain from beacons hardly changed. It is smaller there: 1.0 m [0.5, 1.6] over both, 1.5 m [0.8, 2.2] in the first and 0.3 m [−0.5, 1.4] in the second. Most walks there last only 30 to 40 seconds, and the second mall has few beacons.

### A later visit, first mall

Trained on November walks, tested on 62 walks from December on the floors that were revisited, from both phones.

| Method | Median error, m | Mean error, m [95 % interval] | 90 % within, m | Within 5 m | Right floor |
| --- | --- | --- | --- | --- | --- |
| knn | 5.92 | 8.30 [6.79, 10.05] | 19.9 | 43 % | 85.5 % |
| knn+walk | 5.09 | 6.37 [5.41, 7.50] | 12.3 | 48 % | 94.3 % |
| report | 6.73 | 8.12 [6.93, 9.51] | 15.9 | 36 % | 88.2 % |
| report+walk | 5.92 | 6.65 [5.91, 7.46] | 11.6 | 38 % | 92.0 % |
| signal | 5.91 | 7.16 [6.28, 8.18] | 13.1 | 40 % | 88.5 % |
| signal+walk | 5.32 | 5.48 [4.88, 6.16] | 9.1 | 45 % | 90.8 % |
| hybrid | 5.18 | 6.96 [5.92, 8.17] | 14.5 | 48 % | 88.5 % |
| hybrid+walk | 4.93 | 5.65 [4.86, 6.59] | 10.6 | 52 % | 90.8 % |

## 36 malls (MLoc)

The same test in every mall of the MLoc dataset with recordings: 36 malls, 19,511 walks, each mall trained and tested by itself (`src/mloc_benchmark.py`). Each mall counts once, and intervals resample malls. **First full run, 25 December 2026, commit `f9a17e7`, before the step-length correction above.** A re-run with the corrected method is planned. Only results that the correction can barely change are listed.

### New walks

| Method | Mean error, m [95 % interval] | Median error, typical mall | Within 5 m | Right floor |
| --- | --- | --- | --- | --- |
| knn | 6.72 [6.18, 7.23] | 5.45 | 48 % | 99.3 % |
| knn+walk | 5.76 [5.26, 6.24] | 4.50 | 56 % | 99.6 % |
| report | 7.64 [7.00, 8.27] | 6.89 | 35 % | 99.5 % |
| report+walk | 7.07 [6.43, 7.70] | 6.16 | 41 % | 99.6 % |
| signal | 6.08 [5.49, 6.65] | 4.97 | 52 % | 99.2 % |
| signal+walk | 5.36 [4.83, 5.92] | 4.51 | 59 % | 99.7 % |
| hybrid | 5.86 [5.31, 6.39] | 4.64 | 55 % | 99.2 % |
| hybrid+walk | 5.16 [4.65, 5.69] | 4.12 | 62 % | 99.7 % |

- The best and worst malls have median errors of 2.0 and 7.6 m with `hybrid+walk`.
- The direction shown to a shop was right 88 % of the time [86, 90] over 35 malls. One mall's plans name no shops.
- The hybrid beat k-NN in 33 of 36 malls, by 0.60 m [0.43, 0.76] with step tracking. The new Transformer beat the report's in 34 of 36, by 1.57 m [1.31, 1.85], and k-NN in 30 of 36, by 0.64 m [0.43, 0.85], all without step tracking.
- Two of the 36 are the Hangzhou malls the method was developed on. Without them the typical median is 4.10 m, so they do not explain the result.

### Beacons decide how good a mall is

| Beacons heard per scan | Malls | Typical median, all Wi-Fi scans | Typical median, four scans |
| --- | --- | --- | --- |
| under 3 | 11 | 4.99 m | 7.43 m |
| 3 to 8 | 7 | 3.87 m | 5.27 m |
| over 8 | 18 | 3.63 m | 4.06 m |

Malls with more beacons have lower errors (rank correlation −0.62 with all Wi-Fi scans, −0.80 with four). Walks per floor mattered less (−0.26). This compares malls and does not prove the cause.

### A later visit

Twelve malls were visited again at least a week later. The mean error rose by 3.7 m [0.2, 8.7]. Most of that comes from two malls, where the median went from 3.3 to 25.4 m and from 3.6 to 12.0 m. In the typical mall the median rose by only 0.6 m. Whether the signals had changed, the visitors covered new ground or the floor plan had moved is not yet known; `mloc_benchmark.py explain` is made to tell these apart.

### Other phones: not answered

The first run counted 20 malls for this test. In 16 of them the training walks do not name their phone, and a check of the raw magnetometer values suggests that it is the same model as the "new" phone. Only a few malls test a phone that is known to be different. The rule is now stricter, and the result waits for the re-run.

## Do the directions come out right?

`src/mall_navigation.py evaluate`. From each test waypoint, the route to shops on the same floor was planned twice: from the true position and from the estimated one (`hybrid+walk`, new walks). The first 8 m of the two routes were compared.

| Test | Right direction (within 45°) | Opposite direction |
| --- | --- | --- |
| New walks | 85 % [82 %, 87 %] | 1.5 % |
| New walks, four Wi-Fi scans | 82 % [78 %, 85 %] | 1.9 % |
| Later visit, first mall | 85 % [79 %, 90 %] | 1.6 % |

On new walks, by position error:

| Position error | Right direction |
| --- | --- |
| 0–3 m | 98 % |
| 3–6 m | 94 % |
| 6–10 m | 78 % |
| over 10 m | 57 % |

Routes under about 20 m and wrong floors were left out. Counting wrong floors as wrong directions gives 84 %, 81 % and 78 %. Shop doors are not marked on the plans, so routes end beside the shop.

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

`demo/index.html` replays held-out walks in the second mall and gives live directions to any named shop, across floors. It was made before the step-length correction, which changed that mall's mean error by 0.04 m [−0.11, 0.19].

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

### All 37 malls

`src/mloc_benchmark.py` repeats the test in every MLoc mall ([results](#36-malls-mloc)). The dataset is linked as "All 40GB dataset (8GB compressed)" on [the project page](https://kumius.github.io/MLoc/). The page states no licence, so do not share the files. The zip is read directly and does not need unpacking.

```bat
python src\mloc_benchmark.py inventory --data MLoc.zip --out-dir runs\mloc36
python src\mloc_benchmark.py run --data MLoc.zip --out-dir runs\mloc36
python src\mloc_benchmark.py explain --data MLoc.zip --out-dir runs\mloc36
python src\mloc_benchmark.py summary --out-dir runs\mloc36 --exclude 5dd3d7732a57a34356595932 5dbc1d84c1eb61796cf7c010
```

- `inventory` takes a few minutes and shows how many malls, visits and kinds of phone there are. The dataset leaves out phone models, so phones are told apart by the names of their motion sensors. Different models can share those names.
- `run` trains and tests each mall by itself: new walks, limited Wi-Fi, a later visit (after a break of at least a week) and phones the model never saw, where a mall has enough of them and the recordings name their phone. Malls with other phones come first. Finished malls are kept, so an interrupted run can be repeated with the same command.
- `explain` looks at the malls with a later visit or another phone: had training covered the ground, are the signals still the known ones, and do the errors on a floor share one direction?
- The last command leaves out the two malls the method was developed on.
- `summary.md` counts each mall once and resamples malls, so its intervals describe the next mall rather than the next walk.
- The Random Forest is left out: on new walks it was no better than the other methods in the first two malls, and it is slow on the CPU. Add it with `--models`.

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

- One training seed and one split. The detailed tests come from two malls in one city; the 36-mall test repeats the main ones. Step detection looks up to one second ahead. The surveyors held the phone flat in front of them, which shoppers do not.
- New-walk tests share days, phone and usually route with the training walks. The later visit is the more realistic test.
- Few phones that are known to be different have been tested. The detailed test has one, on 14 slow walks in one mall.
- Without beacons, a phone that limits Wi-Fi scanning still depends on step counting.
- Every mall must be surveyed before this works, and the floor is assumed to stay the same during a walk.
- iPhones [do not let ordinary apps scan for Wi-Fi](https://developer.apple.com/documentation/technotes/tn3111-ios-wifi-api-overview), so an iPhone version would need Bluetooth beacons or another source.

## Next steps

1. Re-run the 36 malls with the corrected step length, and find out why later visits fail badly in two of them.
2. Test more phones. MLoc has few that are known to differ.
3. Make the floor more certain when only beacons are heard, for example with the pressure sensor many phones have.
4. Add the magnetic field, which every phone can read all the time and which does not need beacons.
5. Record a few walks in a local mall with an Android phone and test on them.
