# Test notes: room finder without Wi-Fi, re-tested fairly, and a "photo of the wall map" mode

*Test notes prepared with AI assistance on 24 December 2026.*

Our own replay tests on public shopping-mall recordings, run on 24 December 2026. No new data was collected. Every number below comes from the scripts listed at the end and reproduces exactly on a re-run.

## Summary

1. **"No Wi-Fi matches the Wi-Fi version" is true only for short walks.** Starting from a known point and counting steps (no radio signals) gave a 4.6 m median error against 5.2 m for the project's Wi-Fi/Bluetooth method, on the same 1,474 points. But 74 % of those points lie within 50 m of the start.
2. **It stops holding at about 50 to 60 m of walking.** Beyond 50 m the no-signal version drifts to 8.5 to 9.6 m, while the Wi-Fi/Bluetooth version stays near 5 m. The share of correct directions falls to 74 % (50 to 100 m) and 66 % (over 100 m), against 82 % and 86 %.
3. **A tap about every 50 m repairs it.** If the user confirms their position (a simulated tap, 2 m off on average) about every 50 m, the no-signal version gives 3.4 m at 50 to 100 m and 5.0 m beyond 100 m, with 86 to 88 % correct directions.
4. **Using both is best.** A known start plus Wi-Fi/Bluetooth gave 3.7 m overall and stayed near 5 m beyond 50 m; with taps as well, 3.4 m overall and 92 % correct directions.
5. **A photo of a wall map can work, but less well.** With the map's scale and rotation unknown and learned from the user's taps, the median error was 4.9 m, against 3.8 m when both are known. With only one calibration tap it reached about 10 m after 50 m. In these malls the walkable floor plan added no measurable accuracy over plain step counting from the last tap; it is still needed to plan routes.

## Data

- **Source:** the sample of the Indoor Location Competition 2.0 (MIT licence): two shopping malls in Hangzhou, 14 floors, 1,094 different walks.
- **How it was recorded:** surveyors walked with an Android phone held flat in front of them and tapped their true position at surveyed points, a few per walk. Nearly all walks (1,080) used one phone model.
- **Test walks:** the 219 "new-walk" test walks of the project's own split (a random fifth of the walks on every floor, seed 0). Training used 766 other walks and settings were chosen on 109 validation walks.
- **The walks are short.** Median length 30 m; three quarters are under 60 m; 64 of the 219 are 50 m or longer and 24 are 100 m or longer; the longest is 241 m.
- **Points:** the 219 walks have 1,792 surveyed points, 1,573 after the first one. The Wi-Fi/Bluetooth method has no estimate at 7 of them (no scan had arrived yet), leaving 1,566. Removing the 92 points that serve as taps leaves **1,474 points, scored for every method**.

## Part A: same points, by distance walked

### Methods

| No. | Method | What the phone uses |
| --- | --- | --- |
| 1 | Signals only | The project's own k-nearest-neighbour match on Wi-Fi and Bluetooth scans, then its step tracking and floor plan ("knn+walk"). No starting point is given. |
| 1b | Signals only, limited Wi-Fi | The same with only the first four Wi-Fi scans of each walk, as Android allows ordinary apps (four scans per two minutes). Bluetooth beacons are still used. |
| 2 | Known start, no signals | The user says where they are once. Then steps, compass heading and the floor plan only. Would also run on an iPhone. |
| 3 / 3b | Known start + signals | Methods 2 and 1 (or 1b) together. Android only. |
| 4 | Known start + taps, no signals | Method 2, and the user confirms their position about every 50 m. |
| 5 / 5b | Known start + taps + signals | Everything. |

### What was simulated

- **Known start:** the true first surveyed point, moved by random noise with a mean of 2 m. The floor is taken as known.
- **A tap:** the true position at the first surveyed point 50 m or more after the previous tap, with the same kind of noise. 64 of the 219 walks are long enough to receive at least one tap. Tap points are not scored.
- The noise is drawn once per walk, so every method sees the same start and the same taps.
- Methods with a known start ignore scans from before the start.

### Check against the project's documented results

The Wi-Fi/Bluetooth code was reused unchanged (taken out of `src/mall_positioning.py` without the neural-network parts). It reproduces `docs/MALL.md` exactly:

| | Median, m | Mean, m | 90 % within, m |
| --- | --- | --- | --- |
| knn, documented | 6.14 | 8.13 | 16.5 |
| knn, this run | 6.14 | 8.13 | 16.5 |
| knn+walk, documented | 5.18 | 6.84 | 12.9 |
| knn+walk, this run | 5.18 | 6.84 | 12.9 |
| knn+walk with four Wi-Fi scans, documented | 6.31 | 8.05 | |
| knn+walk with four Wi-Fi scans, this run | 6.31 | 8.05 | 15.3 |

The project's best documented method, "hybrid+walk", is slightly better than knn+walk (5.06 m median, 6.32 m mean). It needs a neural network that could not be run here, so the Wi-Fi/Bluetooth side below is understated by about 0.1 m in the median and 0.5 m in the mean.

### Results on all 1,474 points (219 walks)

Square brackets are 95 % intervals from resampling whole walks 1,000 times. "Right direction" is explained below.

| Method | Median error, m | 90 % within, m | Within 5 m | Right direction |
| --- | --- | --- | --- | --- |
| 1 Signals only | 5.18 [4.67, 5.77] | 13.1 | 48 % [43, 53] | 82 % [79, 85] |
| 1b Signals only, four Wi-Fi scans | 6.25 [5.50, 7.05] | 15.3 | 39 % [34, 44] | 79 % [75, 82] |
| 2 Known start, no signals | 4.62 [4.17, 5.17] | 11.5 | 54 % [49, 60] | 86 % [82, 88] |
| 3 Known start + signals | 3.65 [3.38, 3.97] | 8.4 | 67 % [62, 72] | 90 % [88, 92] |
| 3b Known start + signals, four Wi-Fi scans | 4.07 [3.70, 4.43] | 9.5 | 61 % [56, 66] | 88 % [86, 91] |
| 4 Known start + taps, no signals | 3.88 [3.48, 4.20] | 9.2 | 63 % [58, 67] | 90 % [88, 92] |
| 5 Known start + taps + signals | 3.39 [3.18, 3.58] | 7.4 | 74 % [70, 77] | 92 % [90, 94] |
| 5b The same, four Wi-Fi scans | 3.55 [3.37, 3.79] | 7.6 | 70 % [66, 73] | 92 % [90, 93] |

### Median error by distance walked since the start, m

| Method | 0–20 m | 20–50 m | 50–100 m | 100 m or more |
| --- | --- | --- | --- | --- |
| Points / walks | 595 / 217 | 491 / 149 | 263 / 56 | 125 / 23 |
| 1 Signals only | 4.91 [4.40, 5.53] | 5.56 [4.73, 6.19] | 5.23 [4.11, 6.46] | 5.33 [4.01, 6.56] |
| 1b Signals only, four Wi-Fi scans | 5.29 [4.73, 6.12] | 6.55 [5.63, 7.59] | 7.53 [5.68, 8.77] | 7.98 [5.51, 11.17] |
| 2 Known start, no signals | 3.10 [2.81, 3.33] | 5.31 [4.63, 6.06] | 8.50 [6.35, 10.09] | 9.64 [5.92, 13.47] |
| 3 Known start + signals | 2.88 [2.59, 3.18] | 4.21 [3.81, 4.89] | 5.09 [3.97, 5.90] | 4.80 [3.58, 6.28] |
| 3b The same, four Wi-Fi scans | 2.97 | 4.85 [4.26, 5.38] | 6.12 [5.00, 7.56] | 6.20 [4.62, 8.11] |
| 4 Known start + taps, no signals | 3.07 [2.84, 3.31] | 5.75 [4.90, 6.39] | 3.40 [2.88, 4.19] | 5.02 [3.48, 8.29] |
| 5 Known start + taps + signals | 2.88 | 4.21 | 3.03 [2.68, 3.57] | 3.76 [2.98, 4.11] |
| 5b The same, four Wi-Fi scans | 2.97 | 4.85 | 3.08 [2.62, 3.68] | 4.16 [3.09, 4.85] |

No tap happens before 50 m, so in the first two columns methods 4 and 5 differ from 2 and 3 only through the settings chosen on validation walks.

### Share within 5 m, by distance walked

| Method | 0–20 m | 20–50 m | 50–100 m | 100 m or more |
| --- | --- | --- | --- | --- |
| 1 Signals only | 51 % | 45 % | 48 % | 49 % |
| 2 Known start, no signals | 79 % | 47 % | 26 % [15, 37] | 23 % [8, 39] |
| 3 Known start + signals | 85 % | 59 % | 49 % | 51 % |
| 4 Known start + taps, no signals | 79 % | 43 % | 70 % [61, 80] | 49 % [31, 67] |
| 5 Known start + taps + signals | 85 % | 59 % | 76 % | 72 % |

### Right direction, by distance walked

From each scored point, a route was planned to five randomly chosen named shops on the same floor, once from the true position and once from the estimate. The direction counts as right if the first 8 m of the two routes differ by less than 45°. Routes under about 20 m are left out. A wrong floor counts as a wrong direction. There were 6,731 checks.

| Method | 0–20 m | 20–50 m | 50–100 m | 100 m or more |
| --- | --- | --- | --- | --- |
| 1 Signals only | 81 % [77, 85] | 82 % [78, 86] | 82 % [75, 89] | 86 % [76, 92] |
| 1b Signals only, four Wi-Fi scans | 80 % | 79 % [74, 83] | 77 % [69, 83] | 75 % [59, 87] |
| 2 Known start, no signals | 94 % [92, 96] | 86 % [82, 89] | 74 % [68, 80] | 66 % [49, 83] |
| 3 Known start + signals | 94 % | 88 % [85, 91] | 84 % [77, 90] | 86 % [76, 93] |
| 4 Known start + taps, no signals | 95 % [93, 97] | 86 % [82, 89] | 88 % [83, 93] | 86 % [73, 97] |
| 5 Known start + taps + signals | 94 % | 88 % | 92 % [87, 95] | 91 % [81, 98] |

If wrong floors are left out instead, as the project's own evaluation does, method 1 scores 83.2 %. Its floor was wrong in 1.3 % of checks.

### Where the two cross over

Median error on the same points in finer steps. The last column is how often the no-signal estimate (2) was closer than the Wi-Fi/Bluetooth one (1).

| Metres walked | Points / walks | 1 Signals only | 2 Known start | 4 With taps | 3 Start + signals | 2 closer than 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0–10 | 285 / 188 | 5.1 | 2.6 | 2.5 | 2.5 | 76 % [70, 82] |
| 10–20 | 310 / 189 | 4.7 | 3.6 | 3.5 | 3.2 | 63 % [57, 70] |
| 20–30 | 219 / 144 | 4.7 | 4.6 | 4.7 | 4.0 | 55 % [47, 63] |
| 30–40 | 148 / 104 | 5.8 | 5.6 | 6.2 | 4.4 | 51 % [42, 61] |
| 40–50 | 124 / 81 | 6.5 | 6.6 | 6.8 | 4.7 | 52 % [40, 64] |
| 50–60 | 32 / 26 | 6.1 | 5.4 | 1.9 | 5.4 | 50 % [30, 70] |
| 60–80 | 137 / 54 | 6.0 | 8.5 | 3.3 | 5.4 | 30 % [19, 42] |
| 80–100 | 94 / 38 | 4.5 | 9.0 | 4.5 | 4.5 | 16 % [5, 29] |
| 100–150 | 94 / 23 | 4.7 | 9.6 | 5.0 | 4.5 | 26 % [11, 42] |
| over 150 | 31 / 5 | 6.7 | 9.7 | 4.7 | 7.6 | 48 % [0, 87] |

Difference in median error, method 1 minus method 2 (positive means the known start is better):

| Metres walked | Difference, m |
| --- | --- |
| All points | +0.55 [−0.17, +1.31] |
| 0–20 | +1.81 [+1.27, +2.47] |
| 20–50 | +0.24 [−0.93, +1.33] |
| 50–100 | −3.27 [−4.95, −1.27] |
| 100 or more | −4.31 [−7.98, −0.55] |

Under 50 m the medians are 3.8 m (known start) and 5.1 m (signals). At 50 m or more they are 8.9 m and 5.3 m (388 points on 56 walks).

### Answer to the question

- **Does "no Wi-Fi matches the Wi-Fi version" hold?** Overall, yes: 4.62 m against 5.18 m, and the difference is not clear (+0.55 m [−0.17, +1.31]). But that overall figure is carried by short walks.
- **Where does it stop?** At about 50 to 60 m of walking without a fix. For the first 20 m the known start is clearly better (by 1.8 m). From 20 to 50 m the two are level. From about 60 m the Wi-Fi/Bluetooth version is clearly better, by 3 to 4 m, and the no-signal directions are right only 66 to 74 % of the time.
- **What repairs it?** A position fix about every 50 m. A user tap is one way. Wi-Fi/Bluetooth is another, where a phone can scan and the building has been surveyed.
- **What the earlier claim got wrong.** The earlier figures (4.7 m against 5.1 m) were about right for the points they covered, and they were scored on almost the same points. The mistake was to quote an overall figure without saying that most walks were under 50 m.

## Part B: "photo of the wall map" mode

### Idea

A visitor photographs a wall-mounted floor plan with a "You are here" mark. The app shows a moving dot on the photo using step counting alone. It has no walkable grid, and it does not know the photo's scale or which way the map is turned.

### What was simulated

- The user taps the "You are here" mark (the true start, 2 m off on average).
- The user taps where they are at the first surveyed point 15 m or more along the walk. This is the calibration tap.
- Then either no more taps, or a tap about every 50 m. All taps are 2 m off on average.
- **Estimate** = last tap + scale × rotation × (step track since that tap). Scale and rotation are fitted by least squares to all taps so far, start included.
- Only points after the calibration tap are scored, and tap points are not scored.
- 148 of the 219 walks are long enough to count (71 have no surveyed point after the calibration tap).

### Variants

| | Variant | Meaning |
| --- | --- | --- |
| i | Scale and rotation unknown | A photo of any map |
| ii | Rotation known, scale unknown | The map is drawn north-up, or turned to match the view, and the phone's compass is used |
| iii | Both known | Plain step counting from the last tap, at 0.65 m per step |
| iv | Real floor plan | The project's particle filter on the true walkable grid, given the same taps (for comparison) |

### With a tap about every 50 m (879 points, 148 walks)

| Variant | Median error, m | 90 % within, m | Within 5 m |
| --- | --- | --- | --- |
| i Scale and rotation unknown | 4.90 [4.31, 5.31] | 11.4 | 51 % [45, 56] |
| ii Rotation known | 4.35 [4.07, 4.63] | 8.6 | 60 % [54, 64] |
| iii Both known | 3.80 [3.51, 4.22] | 7.6 | 68 % [62, 73] |
| iv Real floor plan | 3.81 [3.47, 4.23] | 8.9 | 66 % [60, 72] |

By distance since the last tap, median error in metres:

| Variant | 0–20 m (444 points, 148 walks) | 20–50 m (435 points, 85 walks) |
| --- | --- | --- |
| i Scale and rotation unknown | 3.71 [3.38, 4.02] | 6.41 [5.80, 7.33] |
| ii Rotation known | 3.51 [3.17, 3.89] | 5.39 [4.99, 6.06] |
| iii Both known | 3.10 [2.85, 3.40] | 4.77 [4.31, 5.46] |
| iv Real floor plan | 3.10 [2.67, 3.39] | 4.89 [4.16, 5.70] |

With regular taps no scored point is more than 50 m from a tap, so there is no "50 m or more" column here.

### With the calibration tap only, and no more taps (943 points, 148 walks)

Median error in metres, by distance since that tap:

| Variant | All | 0–20 m (326 points) | 20–50 m (302 points, 85 walks) | 50 m or more (315 points, 45 walks) |
| --- | --- | --- | --- | --- |
| i Scale and rotation unknown | 6.32 [5.48, 7.31] | 3.86 [3.58, 4.28] | 7.04 [6.15, 8.09] | 9.76 [7.78, 13.62] |
| ii Rotation known | 5.36 [4.76, 6.15] | 3.53 [3.12, 3.92] | 5.63 [5.02, 6.79] | 8.91 [7.09, 11.32] |
| iii Both known | 4.50 [3.94, 5.01] | 2.93 [2.62, 3.22] | 4.63 [3.89, 5.10] | 6.89 [5.62, 8.37] |
| iv Real floor plan | 4.49 [3.92, 5.10] | 2.92 [2.50, 3.28] | 4.99 [4.11, 5.67] | 8.20 [6.06, 9.99] |

Beyond 50 m from the only tap, the share within 5 m is 17 % (i), 22 % (ii), 28 % (iii) and 28 % (iv).

### How well two taps fix the scale and rotation

- From the start and one calibration tap, the fitted scale had a median of 1.00, with the middle 80 % between 0.72 and 1.33.
- The fitted rotation was off by 11° at the median, and by under 30° in 90 % of cases.
- **A longer first leg did not help.** With the calibration tap at 30 m or more, the rotation error was 10° at the median and under 33° in 90 % of cases. So the error comes from the step track itself (compass and step length), not from the taps.
- With the calibration tap at 30 m or more and regular taps, only 91 walks count (598 points): 4.75 m [4.25, 5.15] for variant i, 4.50 m for ii, 3.81 m for iii and 3.57 m for iv.
- After three or more taps besides the start, the fitted variants looked as good as the known ones (medians 3.4 m for i, 3.3 m for ii, 4.1 m for iii, 4.7 m for iv). That is 60 points on 9 walks, too few to rely on.
- At 7 points the step track had not moved between the taps, so no fit was possible and scale 1 with no rotation was used.

### What Part B shows

- A photo with unknown scale and rotation costs about 1.1 m in the median compared with a known map, given the same taps (4.9 m against 3.8 m), and more between taps (6.4 m against 4.8 m at 20 to 50 m).
- Knowing which way the map is turned recovers about half of that loss.
- One calibration tap is not enough for a long walk: about 10 m after 50 m.
- **The walkable floor plan added no measurable accuracy** in these malls: variants iii and iv are level. Validation walks also switched the floor-plan constraint off for some methods in the first mall. These malls have wide concourses. Narrow corridors may behave differently, and that was not tested. The floor plan is still needed to plan routes and give directions.

## What was tuned, and on which walks

- **Nothing was tuned on the 219 test walks.**
- **Method 1** was set up exactly as the project does: the number of neighbours, the usual error of each kind of scan, and the filter setting were all chosen on the 109 validation walks (64 in the first mall, 45 in the second).
- **Methods 2 to 5:** the filter settings (how much the track may drift, whether the floor plan blocks movement, how far to trust radio estimates) were chosen on the same validation walks, per mall, by lowest mean error. Methods 3 and 5 were chosen on full and limited Wi-Fi together, as the project does.
- **Chosen settings.** First mall: method 2 used no floor-plan constraint; method 4 used it; methods 3 and 5 used low trust in radio estimates (0.15). Second mall: all used the floor-plan constraint; methods 3 and 5 used trust 0.4.
- **Fixed by design, not tuned:** tap and start noise (mean 2 m), tap spacing (50 m), calibration tap (15 m or 30 m), a tap's weight (a position 1 m further from the tap is about 2.7 times less likely), 500 particles, 0.65 m per step.
- **Part B** has no tuned settings. Variant iv reuses method 4's settings.
- The filter is the project's own. One change was needed for taps: a tap always counts in full, whatever trust was chosen for radio estimates and whether or not a step came before it. With no taps, the changed filter gives identical output to the original (checked).

## Limits

- **Replay, not a live test.** Taps and starting points were simulated at surveyed points with random noise. Real taps depend on the user recognising where they are on a map.
- **Phones were held flat in the hand** by trained surveyors, nearly all with one phone model. A phone in a pocket or bag was not tested and is likely to be worse.
- **Few long walks.** Only 56 walks contribute points beyond 50 m and 23 beyond 100 m, so those intervals are wide.
- **Two malls in one city**, with wide concourses. A campus or hospital with narrow corridors may differ.
- **The compass was reliable here** and the maps are drawn north-up, so "rotation known" cost nothing. Steel-framed buildings can disturb a compass.
- **Step length:** 0.65 m per step was chosen from these malls' training walks, so "scale known" also means a typical step length is known.
- **The floor was taken as known** at the start and at each tap. Changing floors without signals was not tested.
- **The Wi-Fi/Bluetooth side** is knn+walk, slightly weaker than the project's best method. It also benefits from test walks made on the same days and routes as the training walks.
- **Full Wi-Fi scanning** (methods 1, 3, 5) is more than Android gives ordinary apps. Rows 1b, 3b and 5b are the realistic ones. iPhones give apps no Wi-Fi scans at all, so only methods 2 and 4 apply there.

## Scripts and how to reproduce

All scripts are in `<scratch>/review2/room_finder/` and need `<scratch>/mall.pkl` (made by `src/mall_data.py`). `<scratch>` stands for the temporary working folder used for these tests; the scripts are not in the repository. Random seeds are fixed. A second full run gave identical numbers.

```bash
cd <scratch>/review2/room_finder
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python stage1_knn.py       # about 45 s: Wi-Fi/Bluetooth estimates and the check against docs/MALL.md
python stage2_methods.py   # about 35 s: settings on validation walks, then all methods on the test walks
python stage3_score.py     # about 20 s: Part A tables (saved in part_a.json and stage3.txt)
python photo_map.py        # about 60 s: Part B tables (saved in part_b.json and photo_map.txt)
python crossover.py        # 1 s: the finer distance table (saved in crossover.txt)
```
