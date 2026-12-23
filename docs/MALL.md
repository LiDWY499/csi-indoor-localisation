# From CSI fingerprints to mall navigation

The long-term goal is an indoor "GPS" that guides people around a shopping mall. This page covers which public data fits that goal, how the models did on it, and what is still missing.

## Summary

- **CSI fingerprints do not suit this goal.** They fail within minutes on one dataset and need survey points centimetres apart on another. Most phones do not give apps CSI anyway.
- **Ordinary phone signals do.** In two real malls, Wi-Fi and Bluetooth strength with step tracking placed held-out walks to 4.9 m (median) and the right floor 98.7 % of the time.
- **The directions were right 85 % of the time** on held-out walks, and 97 % when the position was within 3 m.
- **The report's Transformer was weaker than k-NN.** A new Transformer that reads a scan as a set of signals was 2.1 m better than it and level with k-NN. Averaging the new Transformer with k-NN gave the lowest mean error.
- **A different phone is the main unsolved problem.** Two weeks later, accuracy held for the phone used in the survey and got much worse for a second phone.

## Datasets

| Dataset | What it has | Used here |
| --- | --- | --- |
| [Indoor Location Competition 2.0, sample](https://github.com/location-competition/indoor-location-competition-20) (MIT licence) | Two malls in Hangzhou, 14 floors, 1,095 walks, Wi-Fi, iBeacon, motion sensors, floor plans with shop names | Yes, main test |
| [UJIIndoorLoc](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) | Wi-Fi scans in three university buildings; test part four months later. Read from a [copy on GitHub](https://github.com/ryanmclark/Localization_via_WiFi_Fingerprinting) | Yes |
| [CSUIndoorLoc-CSI-RSSI](https://github.com/EPIC-CSU/csi-rssi-dataset-indoor-nav) | CSI at 180 corridor locations, separate training and test recordings | Yes |
| [OpenCSI](https://figshare.com/articles/dataset/openCSI/19596379) | LTE CSI every centimetre along eight lines, recorded by a robot | Yes |
| [Indoor Location Competition 2.0, full](https://www.microsoft.com/en-us/research/publication/indoor-location-competition-2-0-dataset/) | About 60 GB. The best of 1,170 teams [reached 1.50 m](https://www-users.cse.umn.edu/~fengqian/paper/localization_competition_mobicom23.pdf) under the competition's rules, which are not the ones used here | Next; needs a Kaggle account |
| [MLoc](https://mloc.umn.edu/) | [37 malls](https://feng-qian.github.io/paper/mloc_mobicom22.pdf), Bluetooth, magnetic field and motion sensors | Next |

## Positioning in the malls

`src/mall_positioning.py`. Whole walks are held out. Errors are measured only where the surveyor marked their true position, using signals received up to that moment. All settings were chosen on separate validation walks. "+walk" adds step tracking and the floor plan with a particle filter.

- `report`: the report's Transformer configuration over the last five scans, with a coordinate output.
- `signal`: a new Transformer. Each signal is one token made from its access point, strength and age, so a scan can hold any number of signals. Training hides signals at random and shifts their strength.
- `hybrid`: a weighted average of `knn` and `signal`.

### New walks, both malls

A random fifth of the walks on every floor.

| Method | Median error, m | Mean error, m [95 % interval] | 90 % within, m | Within 5 m | Right floor |
| --- | --- | --- | --- | --- | --- |
| knn | 6.13 | 8.13 [7.36, 8.93] | 16.1 | 42 % | 98.2 % |
| knn+walk | 4.92 | 6.75 [6.00, 7.64] | 12.8 | 51 % | 98.6 % |
| rf | 8.21 | 11.14 [9.88, 12.50] | 21.3 | 24 % | 96.3 % |
| rf+walk | 7.90 | 10.30 [9.00, 11.77] | 19.5 | 28 % | 96.3 % |
| report | 8.43 | 9.94 [9.15, 10.76] | 18.6 | 24 % | 98.3 % |
| report+walk | 7.83 | 9.07 [8.26, 9.96] | 16.6 | 28 % | 98.5 % |
| signal | 6.50 | 7.85 [7.19, 8.53] | 14.7 | 38 % | 98.5 % |
| signal+walk | 5.59 | 6.78 [6.16, 7.45] | 13.1 | 44 % | 98.7 % |
| hybrid | 5.79 | 7.32 [6.66, 7.99] | 14.5 | 42 % | 98.5 % |
| hybrid+walk | 4.92 | 6.24 [5.62, 6.91] | 12.2 | 51 % | 98.7 % |

Paired differences in mean error, with 95 % intervals:

- Adding step tracking helped: −1.08 m [−1.45, −0.72] for the hybrid.
- The hybrid with step tracking beat k-NN with step tracking by 0.51 m [0.16, 0.95], and the report's Transformer by 2.83 m [2.36, 3.33].
- The new Transformer beat the report's by 2.09 m [1.54, 2.66]. Against k-NN there was no clear difference.

The first mall was easier (4.3 m median for `hybrid+walk`) than the second (6.2 m), which has fewer walks per floor and far fewer Bluetooth readings.

### A later visit, first mall

Trained on November walks, tested on December walks on the floors that were revisited. Three of the 63 walks had no scan before their last waypoint and could not be scored.

| Method | Median error, m | Mean error, m [95 % interval] | 90 % within, m | Within 5 m | Right floor |
| --- | --- | --- | --- | --- | --- |
| knn | 5.48 | 7.86 [6.52, 9.47] | 17.9 | 46 % | 92.6 % |
| knn+walk | 5.87 | 9.24 [6.80, 12.10] | 21.5 | 43 % | 97.3 % |
| rf | 8.29 | 8.99 [7.98, 10.11] | 15.6 | 19 % | 97.3 % |
| rf+walk | 7.99 | 9.48 [7.55, 11.75] | 19.1 | 31 % | 96.1 % |
| report | 8.43 | 9.35 [8.43, 10.44] | 17.2 | 21 % | 98.4 % |
| report+walk | 8.70 | 10.56 [8.51, 13.09] | 18.8 | 25 % | 98.4 % |
| signal | 5.76 | 6.79 [6.00, 7.75] | 12.7 | 41 % | 95.7 % |
| signal+walk | 6.03 | 8.84 [6.45, 11.61] | 18.9 | 41 % | 95.3 % |
| hybrid | 5.18 | 6.95 [5.90, 8.23] | 15.1 | 48 % | 95.7 % |
| hybrid+walk | 5.84 | 8.60 [6.38, 11.27] | 19.2 | 41 % | 95.3 % |

Without step tracking, the hybrid beat k-NN by 0.91 m [0.41, 1.43]. With it, results got worse on average, though the interval includes no change. The reason appears to be the phone. This breakdown was made after seeing the results, with one typical filter setting:

| Median error, m | Survey phone, 48 walks | Second phone, 15 walks |
| --- | --- | --- |
| knn | 4.49 | 11.53 |
| knn+walk | 4.42 | 16.70 |
| signal | 5.38 | 6.75 |
| signal+walk | 4.63 | 14.08 |
| hybrid | 4.52 | 9.38 |
| hybrid+walk | 4.54 | 14.66 |

The second phone gave about 4 scans per walk instead of 19, over minutes rather than seconds, so step tracking drifted between them. Android has [limited how often apps can scan](https://developer.android.com/develop/connectivity/wifi/wifi-scan) since version 9, so many current phones may behave this way. The new Transformer coped best with the second phone.

## Do the directions come out right?

`src/mall_navigation.py evaluate`. From each test waypoint, the route to shops on the same floor was planned twice: from the true position and from the estimated one (`hybrid+walk`, new walks). The first 8 m of the two routes were compared.

- Right direction (within 45°): **85 %** [82 %, 88 %].
- Opposite direction: 1.4 %.

| Position error | Right direction |
| --- | --- |
| 0–3 m | 97 % |
| 3–6 m | 94 % |
| 6–10 m | 78 % |
| over 10 m | 55 % |

Routes under about 20 m and wrong floors were left out. Shop doors are not marked on the plans, so routes end beside the shop.

## Four months later, different phones (UJIIndoorLoc)

`src/uji_benchmark.py`. The official test part was recorded about four months after training. There are no motion sensors, so no step tracking. Training used 25 epochs.

| Model | Mean error, m [95 % interval] | Median error, m | Right building and floor |
| --- | --- | --- | --- |
| knn | 7.31 [6.82, 7.83] | 5.18 | 94.1 % |
| rf | 10.69 [10.05, 11.38] | 7.71 | 90.9 % |
| report | 10.36 [9.91, 10.82] | 8.85 | 93.2 % |
| signal | 7.80 [7.42, 8.20] | 6.43 | 95.5 % |
| hybrid | 6.99 [6.61, 7.39] | 5.47 | 95.5 % |

## Why not CSI?

**It changes within minutes.** On CSUIndoorLoc, most training and test recordings of a location were made 6–10 minutes apart. Guessing gives 0.6 % accuracy.

| Model | Right location |
| --- | --- |
| k-NN | 2.9 % |
| SVM | 2.3 % |
| Random Forest | 2.1 % |
| Report's Transformer (12 epochs) | 1.8 % |

This uses this project's own reading of the raw captures. Packets sent one after another agree closely, so the reading looks sound, but packets a few minutes apart in one recording already differ. The dataset authors' own processing may do better.

**It needs an extremely dense survey.** On OpenCSI, models were trained on points a set distance apart along each line and tested on the points midway between them. Mean error in metres, in a 5.1 × 3.5 m area:

| Distance between training points | Constant answer | k-NN | Report's Transformer |
| --- | --- | --- | --- |
| 2 cm | 1.74 [1.71, 1.77] | 0.55 [0.52, 0.59] | 0.61 [0.59, 0.64] |
| 5 cm | 1.75 [1.70, 1.79] | 1.52 [1.44, 1.60] | 1.37 [1.31, 1.43] |
| 10 cm | 1.75 [1.68, 1.82] | 1.68 [1.61, 1.75] | 1.69 [1.61, 1.77] |
| 20 cm | 1.74 [1.66, 1.83] | 1.64 [1.53, 1.75] | 1.63 [1.52, 1.76] |
| 50 cm | 1.72 [1.57, 1.86] | 1.61 [1.47, 1.76] | 1.82 [1.62, 2.02] |
| 100 cm | 1.71 [1.51, 1.90] | 1.69 [1.50, 1.89] | 2.02 [1.74, 2.30] |
| a whole line left out (50 cm gap) | 1.84 [1.68, 2.00] | 1.74 [1.55, 1.94] | 1.48 [1.25, 1.71] |

At 2 cm both methods work. From 10 cm on, neither is much better than a constant answer. This fits the Qiang result in [RESULTS.md](RESULTS.md#locating-points-left-out-of-training), where models could not place new points. A mall cannot be surveyed every 2 cm. The test uses amplitudes only, from one LTE base station.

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

The other datasets:

```bat
python src\uji_benchmark.py --data-dir UJI\data --out-dir runs\uji
python src\csi_extra_datasets.py prepare-csu --data-dir csi-rssi-dataset-indoor-nav --out runs\csu\processed.npz
python src\matched_benchmark.py --processed runs\csu\processed.npz --out-dir runs\csu_benchmark --models knn rf transformer svm --seeds 0 --epochs 12
python src\csi_extra_datasets.py spacing --data data.h5 --out-dir runs\opencsi --epochs 25 --lines
```

## Limits

- One training seed, one split and two malls in one city. Step detection looks up to one second ahead. The surveyors held the phone flat in front of them, which shoppers do not.
- New-walk tests share days, phone and usually route with the training walks. The later visit is the more realistic test.
- Every mall must be surveyed before this works, and the floor is assumed to stay the same during a walk.
- iPhones [do not let ordinary apps scan for Wi-Fi](https://developer.apple.com/documentation/technotes/tn3111-ios-wifi-api-overview), so an iPhone version would need Bluetooth beacons or another source.

## Next steps

1. Make the filter safe when scans are rare: trust steps less as time passes, and detect standing still.
2. Train and test across more phones and malls, with MLoc and the full competition data.
3. Add the magnetic field, which every phone can read all the time.
4. Record a few walks in a local mall with an Android phone and test on them.
