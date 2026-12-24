# From CSI fingerprints to mall navigation

The long-term goal is an indoor "GPS" that guides people around a shopping mall. This page covers which public data fits that goal, how the models did on it, and what is still missing.

## Summary

- **CSI fingerprints do not suit this goal.** They mark a spot, not an area. Models recognised the same spot minutes later 88 % of the time and failed half a metre away, and fingerprints 3 cm apart were already mostly unrelated. Most phones do not give apps CSI anyway.
- **Ordinary phone signals do.** In two real malls, Wi-Fi and Bluetooth strength with step tracking placed held-out walks to 5.1 m (median) and the right floor 99 % of the time.
- **The directions were right 85 % of the time** on held-out walks, and 98 % when the position was within 3 m.
- **It now works on a phone that rarely scans for Wi-Fi.** Bluetooth beacons fill the gaps. For a second phone in the first mall, the median error fell from 13.4 m to 6.4 m, with no change for the survey phone. This needs a mall with beacons.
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
| MLoc, full | [37 malls](https://feng-qian.github.io/paper/mloc_mobicom22.pdf), about 40 GB | Next: `src/mloc_benchmark.py`, no results yet |

## Positioning in the malls

`src/mall_positioning.py`. Whole walks are held out. Errors are measured only where the surveyor marked their true position, using signals received up to that moment. All settings were chosen on separate validation walks.

- `report`: the report's Transformer configuration over the last five scans, with a coordinate output.
- `signal`: a new Transformer. Each signal is one token made from its access point, strength and age, so a scan can hold any number of signals. Training hides signals at random and shifts their strength.
- `hybrid`: a weighted average of `knn` and `signal`.
- `+walk`: adds step tracking and the floor plan with a particle filter.

### New walks, both malls

A random fifth of the walks on every floor.

| Method | Median error, m | Mean error, m [95 % interval] | 90 % within, m | Within 5 m | Right floor |
| --- | --- | --- | --- | --- | --- |
| knn | 6.14 | 8.13 [7.36, 8.92] | 16.5 | 40 % | 97.9 % |
| knn+walk | 5.18 | 6.84 [6.09, 7.70] | 12.9 | 48 % | 98.6 % |
| rf | 8.45 | 10.86 [9.76, 12.05] | 20.4 | 24 % | 96.0 % |
| rf+walk | 8.07 | 9.88 [8.85, 11.07] | 17.9 | 28 % | 96.7 % |
| report | 8.40 | 9.90 [9.17, 10.68] | 18.2 | 23 % | 98.4 % |
| report+walk | 8.24 | 9.88 [9.05, 10.84] | 18.3 | 23 % | 98.3 % |
| signal | 6.25 | 7.57 [6.94, 8.26] | 14.4 | 39 % | 98.1 % |
| signal+walk | 5.67 | 6.80 [6.20, 7.47] | 12.4 | 43 % | 99.4 % |
| hybrid | 5.71 | 7.29 [6.63, 7.95] | 14.8 | 43 % | 98.1 % |
| hybrid+walk | 5.06 | 6.32 [5.72, 6.98] | 11.6 | 50 % | 99.4 % |

Paired differences in mean error, with 95 % intervals:

- Step tracking helped: −0.96 m [−1.34, −0.58] for the hybrid.
- With step tracking, the hybrid beat k-NN by 0.52 m [0.19, 0.91] and the report's Transformer by 3.55 m [2.89, 4.27].
- Without it, the new Transformer beat the report's by 2.32 m [1.84, 2.79] and k-NN by 0.56 m [0.06, 1.06].

The first mall was easier (4.3 m median for `hybrid+walk`) than the second (6.3 m), which has fewer walks per floor and far fewer beacons.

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
| Second phone | 11 | 13.39 / 16.02 | 6.38 / 6.83 | −9.19 [−14.70, −4.68] |
| Survey phone | 48 | 4.21 / 5.18 | 4.51 / 5.17 | −0.01 [−0.22, +0.21] |

Three more walks from the second phone had no Wi-Fi scan at all and could not be placed before. With them, its median is 6.07 m. Its right-floor rate fell from 97 % to 90 % on the same waypoints: beacons seem to say less about the floor. Why has not been checked; hearing them through open atriums is one possibility.

On new walks in both malls the change was +0.07 m [−0.15, +0.30], so normal phones lost nothing measurable.

**Simulated limit.** The new-walk test with only the first four Wi-Fi scans of each walk. Median / mean error in metres.

Both malls:

| Method | All Wi-Fi scans | Four scans, beacons used | Four scans, beacons ignored |
| --- | --- | --- | --- |
| knn+walk | 5.18 / 6.84 | 6.31 / 8.05 | 6.97 / 8.85 |
| rf+walk | 8.07 / 9.88 | 8.85 / 10.50 | 10.18 / 12.07 |
| report+walk | 8.24 / 9.88 | 8.94 / 10.47 | 11.21 / 12.94 |
| signal+walk | 5.67 / 6.80 | 6.65 / 7.84 | 7.84 / 9.18 |
| hybrid+walk | 5.06 / 6.32 | 5.85 / 7.27 | 6.53 / 8.24 |

A third mall (MLoc sample, 16 test walks on one floor), which was not used to choose anything. It was also run once with the first version, before the correction above:

| Method | All Wi-Fi scans | Four scans, beacons used | Four scans, beacons ignored |
| --- | --- | --- | --- |
| knn+walk | 3.50 / 4.21 | 3.59 / 4.36 | 13.21 / 19.37 |
| rf+walk | 3.48 / 4.65 | 4.47 / 5.32 | 16.48 / 19.66 |
| report+walk | 7.85 / 8.39 | 6.75 / 8.31 | 13.04 / 15.16 |
| signal+walk | 4.24 / 4.89 | 4.40 / 5.01 | 17.52 / 21.47 |
| hybrid+walk | 3.54 / 4.32 | 3.99 / 4.62 | 16.67 / 20.26 |

The gain is large in the third mall, where walks last about a minute and a half and beacons are everywhere: −15.6 m [−19.0, −9.8] in mean error for `hybrid+walk`. In the first two malls it is −0.97 m [−1.84, −0.20], partly because most walks last only 30 to 40 seconds and partly because the second mall has few beacons.

### A later visit, first mall

Trained on November walks, tested on 62 walks from December on the floors that were revisited, from both phones.

| Method | Median error, m | Mean error, m [95 % interval] | 90 % within, m | Within 5 m | Right floor |
| --- | --- | --- | --- | --- | --- |
| knn | 5.92 | 8.30 [6.79, 10.05] | 19.9 | 43 % | 85.5 % |
| knn+walk | 5.21 | 6.28 [5.36, 7.39] | 12.1 | 47 % | 94.3 % |
| rf | 8.43 | 9.89 [8.57, 11.40] | 17.0 | 22 % | 87.8 % |
| rf+walk | 8.26 | 8.06 [7.06, 9.05] | 13.4 | 27 % | 92.4 % |
| report | 6.73 | 8.12 [6.93, 9.51] | 15.9 | 36 % | 88.2 % |
| report+walk | 5.89 | 6.64 [5.90, 7.43] | 11.8 | 37 % | 92.0 % |
| signal | 5.91 | 7.16 [6.28, 8.18] | 13.1 | 40 % | 88.5 % |
| signal+walk | 5.30 | 5.67 [5.07, 6.34] | 9.8 | 47 % | 90.8 % |
| hybrid | 5.18 | 6.96 [5.92, 8.17] | 14.5 | 48 % | 88.5 % |
| hybrid+walk | 5.17 | 5.68 [4.91, 6.57] | 10.4 | 47 % | 90.8 % |

## Do the directions come out right?

`src/mall_navigation.py evaluate`. From each test waypoint, the route to shops on the same floor was planned twice: from the true position and from the estimated one (`hybrid+walk`, new walks). The first 8 m of the two routes were compared.

| Test | Right direction (within 45°) | Opposite direction |
| --- | --- | --- |
| New walks | 85 % [83 %, 88 %] | 1.5 % |
| New walks, four Wi-Fi scans | 82 % [78 %, 84 %] | 1.9 % |
| Later visit, first mall | 88 % [82 %, 92 %] | 1.5 % |

On new walks, by position error:

| Position error | Right direction |
| --- | --- |
| 0–3 m | 98 % |
| 3–6 m | 94 % |
| 6–10 m | 80 % |
| over 10 m | 56 % |

Routes under about 20 m and wrong floors were left out. Shop doors are not marked on the plans, so routes end beside the shop.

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

- **Same spot:** 300 packets from the last tenth of each reference recording. Training used the first 80 %.
- **Moved:** the dataset's test recordings, scored against where each test point really was.

| Model | Same spot: right location | Moved: right location | Moved: mean error |
| --- | --- | --- | --- |
| k-NN | 88.3 % | 2.9 % | 29.9 |
| SVM | 87.9 % | 2.3 % | 29.8 |
| Random Forest | 81.7 % | 2.1 % | 29.8 |
| Report's Transformer (12 epochs) | 59.3 % | 1.8 % | 29.1 |
| One fixed answer | – | – | 23.2 |
| Random guess | 0.6 % | 0.6 % | 31.3 |

At the same spot the fingerprint lasts for minutes. Half a metre away nothing is left of it: k-NN's answers were at the right access point 23 % of the time, where chance is about 20 %.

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

### All 37 malls

`src/mloc_benchmark.py` repeats the test in every MLoc mall. There are no results yet. The dataset is linked as "All 40GB dataset (8GB compressed)" on [the project page](https://kumius.github.io/MLoc/). The page states no licence, so do not share the files. The zip is read directly and does not need unpacking.

```bat
python src\mloc_benchmark.py inventory --data MLoc.zip --out-dir runs\mloc37
python src\mloc_benchmark.py run --data MLoc.zip --out-dir runs\mloc37
python src\mloc_benchmark.py summary --out-dir runs\mloc37
```

- `inventory` takes a few minutes and shows how many malls, visits and kinds of phone there are. The dataset leaves out phone models, so phones are told apart by the names of their motion sensors. Different models can share those names.
- `run` trains and tests each mall by itself: new walks, limited Wi-Fi, a later visit (after a break of at least a week) and phones the model never saw, where a mall has enough of them. Malls with other phones come first. Finished malls are kept, so an interrupted run can be repeated with the same command.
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

- One training seed, one split and two malls in one city. Step detection looks up to one second ahead. The surveyors held the phone flat in front of them, which shoppers do not.
- New-walk tests share days, phone and usually route with the training walks. The later visit is the more realistic test.
- Only one other phone model has been tested, on 14 walks in one mall. Its walks were slow, with long stops.
- Without beacons, a phone that limits Wi-Fi scanning still depends on step counting.
- Every mall must be surveyed before this works, and the floor is assumed to stay the same during a walk.
- iPhones [do not let ordinary apps scan for Wi-Fi](https://developer.apple.com/documentation/technotes/tn3111-ios-wifi-api-overview), so an iPhone version would need Bluetooth beacons or another source.

## Next steps

1. Test many phones: the full MLoc and competition data.
2. Make the floor more certain when only beacons are heard, for example with the pressure sensor many phones have.
3. Add the magnetic field, which every phone can read all the time and which does not need beacons.
4. Record a few walks in a local mall with an Android phone and test on them.
