# Own tests on recorded mall walks: finding a companion from what two phones hear, and the cost of step-free routes

*Test notes prepared with AI assistance on 24 December 2026.*

These are our own experiments on public recordings, run on 24 December 2026. They are not results from the literature. Nothing was added to the project repository; the scripts are listed at the end.

## Summary

1. **Companion finder, best case.** Comparing the Wi-Fi signals two phones hear gives a rough distance only when the phones are within about 50 m of each other on the same floor. Fitted in one mall and scored in another, the median error was about 4 m when the phones were truly within 10 m, 6 m at 10–25 m and 11–14 m at 25–50 m. Beyond 50 m it can only say "far".
2. **Floors.** A yes/no "same floor?" answer was poor (64–72 % balanced accuracy, where 50 % is guessing). People directly above or below each other, one floor apart, were called "same floor" 81 % of the time. However, a "within 10 m" reading almost never came from another floor (0–1 % of such readings).
3. **The best case is not what a store app gets.** Those figures need a fresh Wi-Fi scan about every 2 seconds, which the survey phone had. With one scan per 30 seconds (the limit for ordinary Android apps), the estimate did not move during 68–70 % of 10 m changes in distance, and a "within 10 m" reading was right only 20–31 % of the time in the two main malls. Bluetooth beacons alone worked only in the mall with dense beacons. Ordinary iPhone apps cannot scan Wi-Fi at all.
4. **Verdict on the companion finder.** It does not look strong enough to be an app on its own. It could serve as a coarse "very close / nearby / not nearby" hint inside an Android app. It gives no direction, and it cannot say which floor.
5. **Step-free routes.** Only one of the two malls has lifts and escalators labelled on its plan. There, on trips between two floors linked by both, the lift-only route was longer in 31 % of trips with the project's router as written, and in 47 % when more escalators are recognised. When it was longer, the extra walk was typically 18–19 m, and 50–56 m for the worst tenth. The median trip was 106–111 m.

## Data

- **Malls 1 and 2:** the sample of the Indoor Location Competition 2.0 data (two shopping malls in Hangzhou, 14 floors). After removing one duplicate there are 1,094 walks: 641 in Mall 1 (5 floors) and 453 in Mall 2 (9 floors). They were recorded in November and December 2019 on several days. All but 14 walks come from one phone model, held in the hand by a surveyor who tapped their true position at waypoints.
- **Mall 3:** the sample of the MLoc data (one floor of a third mall, 79 walks from March to August 2020, phone model not recorded). It was downloaded for this test and was not used to fit or choose anything.
- **What a walk contains:** a Wi-Fi scan about every 2 seconds (median gap 2.0–2.1 s; a median of 208 Wi-Fi sources per scan in Mall 1 and 165 in Mall 2), Bluetooth beacon readings, and motion sensors. The median walk lasts 31 seconds.
- **Not simultaneous.** No two recordings were made at the same time. Every "pair of phones" below is a scan from one walk compared with a scan from a different walk, recorded minutes to days apart (months in Mall 3). True distance comes from the surveyors' waypoints, assuming steady walking between them.

## Part 1: can two phones tell how close they are?

### Method

- **Pairs.** For each mall: 25,000 pairs of scans on the same floor from different walks, with 5,000 in each true-distance band (0–10, 10–25, 25–50, 50–100, 100–200 m); and 12,000 pairs at random places on one floor plus 12,000 pairs on different floors.
- **What is compared.** Only the two scans, with no map and no survey. Eight numbers per pair, including: the similarity of the two strength lists (cosine), the share of sources both phones hear, the average difference in strength over shared sources, and the strength of the best source both hear.
- **Models.** A boosted-tree model that is forced to be monotone (more similar can only mean closer), fitted to distance, and a second one fitted to "same floor or not". A one-number version using only the cosine similarity is reported alongside. All were fitted on one mall and scored on another: Mall 2 → Mall 1, Mall 1 → Mall 2, and Malls 1+2 → Mall 3. Nothing was fitted on the mall being scored.
- **Scan types.** (1) Wi-Fi about every 2 s, as recorded. (2) The same plus beacons. (3) Wi-Fi at most once per 30 s, with the last scan reused in between, so the estimate goes stale. (4) Bluetooth beacons only, every 2 s.
- **Moving tests.** One phone "stands still" at a scan from another walk on the same floor; the other follows a recorded walk (5 random still positions per walk, plus up to 3 that the walk passes within 5 m of).
- **Intervals.** 95 % intervals in square brackets come from redrawing walks with replacement (a pair counts as often as both of its walks were drawn). They describe these malls, not the spread across buildings or phones.
- **The 14 walks from the second phone model** were left out of everything except the phone comparison.

### Result 1: distance, with Wi-Fi about every 2 s

Median absolute error in metres; 5,000 pairs per cell (5,004 in Mall 2).

| True distance | Mall 1 | Mall 2 | Mall 3 |
| --- | --- | --- | --- |
| 0–10 m | 3.8 [3.5, 4.2] | 3.6 [3.2, 4.2] | 2.3 [2.2, 2.6] |
| 10–25 m | 6.2 [5.6, 6.9] | 6.0 [5.4, 6.9] | 5.7 [4.7, 6.4] |
| 25–50 m | 14.0 [12.6, 15.5] | 11.3 [10.0, 12.7] | 13.7 [11.9, 15.6] |
| 50–100 m | 25.6 [23.3, 28.2] | 22.4 [19.7, 25.3] | 28.5 [22.5, 33.8] |
| 100–200 m | 16.8 [15.0, 18.3] | 35.9 [29.6, 43.2] | 70.2 [63.8, 75.9] |

- **Where it is informative.** Within 0–50 m the estimate ranks pairs well (rank agreement 0.81, 0.75 and 0.80 in the three malls, where 1 is perfect). Beyond 50 m it does not (0.41, 0.51, 0.39), because the phones share almost no signals.
- **Metres do not carry over between buildings at longer range.** Pairs truly 100–200 m apart were estimated at a median of 115 m in Mall 1, 92 m in Mall 2 and 88 m in Mall 3. An app should show words ("very close", "nearby", "far"), not metres.
- **The one-number version** (cosine similarity alone) was close in Mall 1 (4.1 m at 0–10 m) but worse in Mall 2 (6.9 m) and Mall 3 (4.0 m).

### Result 2: what a reading means, for two people at random places on one floor

Wi-Fi about every 2 s; 12,000 pairs per mall.

| | Mall 1 | Mall 2 | Mall 3 |
| --- | --- | --- | --- |
| Pairs truly within 10 m | 1.9 % | 2.1 % | 3.4 % |
| Of those, the app says "within 10 m" | 56 % [45, 65] | 62 % [50, 72] | 80 % [66, 89] |
| When the app says "within 10 m", it is true | 53 % [42, 64] | 36 % [27, 46] | 47 % [39, 56] |
| True distance when the app says 0–10 m (10th / median / 90th percentile) | 3 / 9 / 21 m (237 readings) | 4 / 13 / 26 m (436) | 4 / 10 / 21 m (693) |
| ... when it says 10–25 m | 9 / 21 / 38 m (799) | 14 / 30 / 54 m (1,935) | 14 / 31 / 86 m (1,934) |
| ... when it says 25–50 m | 22 / 39 / 63 m (1,605) | 29 / 54 / 92 m (3,228) | 43 / 95 / 161 m (3,645) |
| ... when it says over 50 m | 47 / 86 / 139 m (9,358) | 55 / 93 / 141 m (6,401) | 83 / 176 / 290 m (5,728) |

So "within 10 m" really means "probably within about 25 m".

### Result 3: same floor or not

Wi-Fi about every 2 s; 12,000 same-floor and 12,000 different-floor pairs per mall. Mall 3 has one floor.

| | Mall 1 | Mall 2 |
| --- | --- | --- |
| Balanced accuracy (50 % = guessing) | 64 % [63, 65] | 72 % [70, 75] |
| Ranking score, AUC (0.5 = guessing, 1 = perfect) | 0.70 [0.68, 0.72] | 0.81 [0.78, 0.84] |
| Same floor, within 25 m: called "same" | 98 % (1,038 pairs) | 100 % (1,288) |
| Same floor, 25–75 m apart: called "same" | 64 % (4,981) | 89 % (5,324) |
| Same floor, over 75 m apart: called "same" | 17 % (5,981) | 60 % (5,388) |
| Other floor, one floor apart: called "other" | 74 % (4,720) | 54 % (2,809) |
| Other floor, two or more apart: called "other" | 91 % (7,280) | 72 % (9,191) |

- **Far apart on one floor looks like another floor.** Both share few signals.
- **Directly above or below looks like the same floor.** In Mall 2, floors F1–F8 are drawn in one frame, so horizontal distance between floors is known. Of 59 pairs one floor apart and within 15 m horizontally, 81 % were called "same floor". Of 234 pairs two or more floors apart, 56 % were.
- **A "within 10 m" reading is still rarely another floor.** For those same pairs directly above or below, the distance model said "within 10 m" for 2 % (one floor apart) and 0 % (two or more), and "within 25 m" for 31 % and 1 %.
- **For two random people anywhere in the mall** (they share a floor 20 % of the time in Mall 1 and 14 % in Mall 2): when the app said "within 10 m", they were on the same floor within 15 m in 75 % (Mall 1) and 64 % (Mall 2) of cases, on the same floor but further in 25 % and 35 %, and on another floor in 0 % and 1 %. This rests on 238 and 437 such readings. Adding the same-floor model as a second check changed nothing.

### Result 4: getting closer or further away

Wi-Fi about every 2 s. Each stretch is a part of a walk over which the true distance to the still phone changed by 10 m or more. "Right" means the estimate moved the same way; an unchanged estimate counts as not right. A coin toss would score about 50 %.

| | Mall 1 | Mall 2 | Mall 3 |
| --- | --- | --- | --- |
| Walks / sequences | 605 / 3,025 | 438 / 2,190 | 79 / 395 |
| All stretches: right | 65 % [63, 67] of 4,000 | 62 % [59, 64] of 2,764 | 51 % [47, 56] of 597 |
| Within 50 m of the still phone: right | 81 % [78, 83] of 1,478 | 76 % [73, 80] of 974 | 79 % [71, 87] of 115 |
| Both ends beyond 50 m: right | 57 % [54, 59] of 2,522 | 54 % [51, 57] of 1,790 | 45 % [39, 50] of 482 |
| Changes of 25 m or more, within 50 m: right | 91 % [88, 94] of 377 | 86 % [81, 92] of 213 | too few |

### Result 5: arrival

Wi-Fi about every 2 s. An approach is a walk that starts 20 m or more from the still phone and passes within 5 m of it.

| | Mall 1 | Mall 2 | Mall 3 |
| --- | --- | --- | --- |
| Approaches | 882 | 544 | 123 |
| App said "within 8 m" at some point | 74 % [69, 78] | 69 % [64, 74] | 76 % [64, 87] |
| True distance when it first said so, median | 8.3 m [7.7, 9.1] | 8.7 m [7.6, 10.0] | 13.4 m [11.0, 14.9] |
| ... 90th percentile | 20.5 m [19.2, 21.7] | 21.4 m [19.8, 24.1] | 21.7 m [19.4, 22.9] |
| Said it while still over 15 m away | 22 % [18, 26] | 25 % [20, 32] | 38 % [26, 50] |
| Walks never within 25 m: said "within 8 m" anyway | 0 % of 2,529 | 0 % of 1,823 | 0 % of 337 |

It misses about a quarter of real arrivals, and almost never announces one for somebody far away.

### Result 6: the scan types a real app gets

Each cell gives Mall 1 / Mall 2 / Mall 3, always scored in the unseen mall.

| | Wi-Fi every ~2 s | Wi-Fi every ~2 s plus beacons | Wi-Fi once per 30 s | Beacons only |
| --- | --- | --- | --- | --- |
| Median error, truly 0–10 m apart | 3.8 / 3.6 / 2.3 m | 4.3 / 3.5 / 2.8 m | 7.6 / 5.7 / 2.5 m | 5.3 / 19.3 / 4.3 m |
| Median error, truly 10–25 m apart | 6.2 / 6.0 / 5.7 m | 6.8 / 6.6 / 4.4 m | 7.9 / 6.8 / 6.8 m | 6.8 / 29.7 / 4.8 m |
| "Within 10 m" is true (random pairs on one floor) | 53 / 36 / 47 % | 55 / 30 / 55 % | 31 / 20 / 33 % | 38 / 19 / 63 % |
| Truly within 10 m and the app says so | 56 / 62 / 80 % | 54 / 57 / 73 % | 29 / 49 / 79 % | 41 / 35 / 46 % |
| Closer or further, within 50 m: right | 81 / 76 / 79 % | 75 / 63 / 71 % | 20 / 20 / 40 % | 52 / 38 / 78 % |
| ... estimate unchanged | 2 / 5 / 3 % | 2 / 6 / 3 % | 69 / 69 / 50 % | 14 / 31 / 6 % |
| Arrival announced | 74 / 69 / 76 % | 72 / 72 / 82 % | 27 / 45 / 64 % | 63 / 51 / 71 % |
| True distance at announcement, median | 8.3 / 8.7 / 13.4 m | 8.2 / 11.7 / 10.7 m | 6.1 / 8.7 / 9.9 m | 9.8 / 17.6 / 7.5 m |
| Same floor, balanced accuracy | 64 / 72 % / – | 63 / 68 % / – | 64 / 72 % / – | 57 / 55 % / – |
| "Within 10 m" reading that is another floor | 0 / 1 % / – | 2 / 1 % / – | 2 / 12 % / – | 25 / 13 % / – |

- **Wi-Fi once per 30 s.** This is what an ordinary Android app gets in the foreground (four scans per two minutes since Android 9). The recorded walks are short, so most have one or two such scans. Between scans the estimate is frozen: it did not change over 68 % (Mall 1), 70 % (Mall 2) and 50 % (Mall 3) of all 10 m stretches. Arrival was announced in only 27 % of 678 approaches in Mall 1 and 45 % of 338 in Mall 2.
- **Beacons only.** Beacons were heard at 89 % of 2-second ticks in Mall 1, 52 % in Mall 2 and 100 % in Mall 3. Results follow that order: usable in Mall 3, middling in Mall 1, poor in Mall 2. Where beacons were sparse the app also announced arrivals for people never within 25 m (5 % [4, 7] of 1,193 walks in Mall 2).
- **Adding beacons to Wi-Fi did not help**, and it carried over between malls slightly worse.

### Result 7: a different phone model

Mall 1 only, model fitted on Mall 2. The other phone's scans are compared with the survey phone's November scans. The control is the survey phone's own December walks on the same floors, compared the same way.

| | Other phone model | Survey phone (control) |
| --- | --- | --- |
| **Wi-Fi scans:** walks / scans | 11 / 50 | 24 / 646 |
| Near (10 m or less) ranked above far (25 m or more) by raw similarity, AUC | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] |
| Median similarity when truly 0–10 m apart | 0.74 | 0.82 |
| Median error, truly 0–10 m apart | 11.3 m [6.2, 14.8] | 3.9 m [3.0, 4.9] |
| Median error, truly 10–25 m apart | 7.9 m [6.0, 11.0] | 6.6 m [5.4, 8.0] |
| Truly within 10 m and the app says so | 17 % | 55 % |
| Same floor, AUC | 0.63 [0.57, 0.68] | 0.72 [0.66, 0.77] |
| **Beacons only:** walks / scans | 14 / 3,154 | 24 / 714 |
| Near ranked above far, AUC | 0.95 [0.92, 0.98] | 0.96 [0.93, 0.99] |
| Median error, truly 0–10 m apart | 6.4 m [4.9, 8.4] | 4.2 m [3.5, 5.8] |
| Truly within 10 m and the app says so | 40 % | 53 % |

With another phone model the ordering still works, but the metres read too far: the other phone looks less similar at the same distance. This is 50 Wi-Fi scans from the first seconds of 11 walks, so it is a warning, not a measurement.

### Result 8: same day against different days

Wi-Fi about every 2 s, model estimate.

| | Mall 1 | Mall 2 | Mall 3 |
| --- | --- | --- | --- |
| Median error at 0–10 m, same day | 3.7 m (3,781 pairs) | 3.4 m (3,459) | 2.3 m (4,791) |
| Median error at 0–10 m, different days | 4.4 m (1,219) | 4.4 m (1,545) | 6.4 m (209) |
| Median error at 10–25 m, same day / different days | 6.3 / 6.1 m | 6.1 / 5.9 m | 5.9 / 4.0 m |
| Same floor AUC, same day / different days | 0.71 / 0.69 | 0.78 / 0.84 | – |

Days apart made little difference in Malls 1 and 2. In Mall 3 the different days are up to four and a half months apart and the short-range error was larger, on 209 pairs. Two real phones would scan at the same moment, so this does not count against the idea.

### Is the companion finder useful?

- **Informative range:** about 0–50 m on the same floor. Beyond that it says "far", and whether you are getting closer is a coin toss (54–57 % right).
- **What it can say, at best:** "very close" (probably within about 25 m and on your floor), "nearby", or "not nearby: further along this floor or on another floor". It gives no direction to walk in.
- **What blocks it in practice:**
  - **Android:** the good results need Wi-Fi scans every couple of seconds. Ordinary apps get about one per 30 seconds.
  - **iPhone:** ordinary apps cannot scan Wi-Fi, so this is Android-only unless a venue has beacons.
  - **Beacons:** they must be dense, and most venues have none.
  - **Different phones:** distances need per-phone correction.
- **Verdict:** weak as a stand-alone app. It may be worth keeping as a "you are very close" hint inside an Android app that already scans.
- **Not tested here:** phones measuring each other directly over Bluetooth, and air-pressure sensors for the floor question.

### Limits of Part 1

- **Not simultaneous.** Scans recorded at the same moment would share short-lived signals such as phone hotspots, which might help a little.
- **One phone model, held in the hand by surveyors.** Pockets and bags were not tested. The other-phone check is tiny.
- **Short walks.** The median is 31 seconds, so approaches are short, and the "still" phone is a single scan; a phone that really stands still could average several.
- **Three open-plan malls in China.** Offices, hospitals and stations have more walls and may behave differently.
- **Throttling was simulated** by dropping scans from recordings made without it.
- **Choices made after seeing first results.** The 50 m split in Result 4 and the floor analysis of "within 10 m" readings were added after the first run. They are extra ways of reading the same outputs; no model was changed or tuned on a scored mall. The 10 m, 8 m and 25 m thresholds were fixed beforehand.
- **The model assumes all distance bands are equally likely** (it was fitted on equal numbers per band).

## Part 2: what do step-free routes cost?

### Method

- **Router.** The project's own route planner (`src/mall_navigation.py`): a half-metre grid of walkable cells per floor, with routes that keep to the middle of corridors. It links two floors through a lift or escalator that appears on both floors with its centre within 3 m, and charges the same fixed penalty (worth 25 m) for either.
- **Trips.** For every pair of floors that both a lift and an escalator link directly: 150 random walkable start cells on one floor to 6 random named shops on the other, in both directions. For each trip, the best route with any connector is compared with the best route with lifts only. Distances are walking metres along the chosen route; the ride itself is not counted.
- **Two readings of the plan.** (a) The router as written. (b) The same, but an escalator is also linked between adjacent floors when its outline on one floor overlaps its outline on the next by at least a tenth. The plan draws escalator wells with different outlines on each floor, so their centres are often 4–10 m apart and the 3 m rule misses most of them. Reading (b) is an assumption about the drawing, not something checked on site.
- **Intervals** come from redrawing ordered floor pairs with replacement.

### What the plans contain

- **Mall 1:** no lifts or escalators are labelled on any of its five floor plans. The router cannot change floors there at all, so this mall could not be tested.
- **Mall 2:** nine floors. On F1–F8 each floor has 5 lifts (6 on F6), in the same place on every floor, and 3 to 9 escalator outlines. Each shape appears twice in the plan file. The basement B1 is drawn in a different frame: its lifts do not line up with the floors above (nearest match 71 m away), so the router cannot link B1 to any other floor.

### Result (Mall 2)

| | Router as written | Escalators also linked where outlines overlap |
| --- | --- | --- |
| Floor pairs with a direct lift | 28 of 36 | 28 of 36 |
| Floor pairs with a direct escalator | 16 | 18 |
| Floor pairs with both (tested) | 16 | 18 |
| Trips | 28,800 | 32,400 |
| Median trip with any connector | 111 m | 106 m |
| Best route uses an escalator | 33 % [26, 40] | 50 % [42, 58] |
| Lift-only route longer by more than 1 m | 31 % [24, 37] | 47 % [41, 55] |
| Lift-only route longer by more than 20 m | 14 % [11, 18] | 23 % [18, 27] |
| Extra walking, all trips: median | 0 m [0, 0] | 0 m [0, 5] |
| Extra walking, all trips: 90th percentile | 25 m [21, 32] | 37 m [31, 43] |
| Extra walking, all trips: mean | 7.2 m [5.4, 9.1] | 11.7 m [9.6, 14.0] |
| Extra walking when the lift-only route is longer: median / 90th percentile | 18 m / 50 m | 19 m / 56 m |

- **Reading it.** With five lifts spread over each floor, at least half of trips lose nothing by going step-free. Between a third and a half are longer, usually by under 20 m on a trip of about 110 m, and about one trip in ten is 25–37 m longer or more.
- **The router as written already leans on lifts.** Because the 3 m rule misses most escalators, its "any connector" routes use a lift in two thirds of these trips. Anyone using it for general directions should know it under-uses escalators.
- **In 1.0–1.6 % of trips the lift-only route was shorter in metres**, because the router minimises a cost that also penalises walking close to walls.

### What this leaves out

- **Chains over several floors.** The router only links two floors through one connector present on both. A real escalator journey over three floors, with a walk between escalators, is not modelled. The 16–18 pairs with a "direct escalator" include non-adjacent floors where escalator wells are stacked.
- **Eight of 36 floor pairs** (all those involving B1) have no link at all in the router.
- **Stairs** are ignored by the router (147 staircases are drawn on Mall 2's plans).
- **Lift waiting time, crowding and lift outages** are not modelled, and these often matter more to step-free users than metres.
- **Direction of escalators** (up or down) is unknown from the plan.
- **One mall.** Its five lifts per floor may be generous compared with other buildings.

## How to reproduce

All scripts are in `<scratch>/review2/companion/`. `<scratch>` stands for the temporary working folder used for these tests; the scripts are not in the repository.

```bash
<scratch>/review2/companion/run_all.sh
```

- It takes about a minute and a half on two cores and writes `results.txt` in that folder. Random seeds are fixed; a second run gave identical result files.
- `common.py` builds the scan tables and pair features, `companion.py <all|wifi|wifi30|beacon>` runs Part 1 for one scan type, `stepfree.py` runs Part 2, and `show.py` and `show_stepfree.py` print the tables.
- Inputs: the cached mall recordings at `<scratch>/mall.pkl` and the MLoc sample unzipped at `<scratch>/ds/mloc_sample/`.
