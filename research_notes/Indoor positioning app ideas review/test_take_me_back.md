# Test: can "take me back" retrace a route from what the phone recorded on the way in?

*Test notes prepared with AI assistance on 24 December 2026.*

Our own test on public recordings, run 24 December 2026. Not web research.

## Summary

1. On 40 real out-and-back trips of about 50 m each way in two shopping malls, **simply counting the same number of steps back** along the recorded route was within 5 m when the app said "arrived" on **78 % of trips (95 % interval 62–90 %)**, with a median error of 2.7 m and 95 % within 10 m.
2. That is far better than the earlier test in this project (28–45 % within 5 m). The earlier test measured straight-line error from 2-D step tracking, where compass errors count, and its heading-matching filter tended to lag. When you retrace a recorded route, only progress along the route matters.
3. **Matching the return against Wi-Fi scans, Bluetooth beacons or the magnetic field recorded on the way in did not improve on step counting.** Step count plus magnetic field: 78 % within 5 m; plus Wi-Fi every 30 s: 78 %; plus beacons: 68 %. All intervals overlap.
4. The reason for Wi-Fi: two scans taken 0–2 m apart were on average no more alike than two taken 10–12 m apart (likeness 0.73 against 0.69), so Wi-Fi cannot say where you are along a 50 m route. The best-matching outbound scan was a median 6.6 m from the true spot.
5. So route matching is not needed to "rescue" the idea. Step counting alone looks workable on iPhone and Android for short routes walked by the same person with the phone held flat. Pocket carrying, longer routes and floor changes are untested.

## Data

- Indoor Location Competition 2.0 sample (MIT licence): two shopping malls in Hangzhou, recorded by surveyors holding an Android phone (OPPO PBCM10) flat in front of them. Surveyors tapped their true position at waypoints.
- A "trip" is a pair of recordings on the same floor whose surveyed points show the same route walked in opposite directions for 40 m or more, staying within 3 m of each other. One recording stands for the walk in, the other for the walk back. This is the same selection as the earlier test: 40 pairs (32 in mall 1, 8 in mall 2).
- Route length one way: median 51 m, range 42–94 m. About 82 steps each way.
- Time between the two recordings: 35 pairs within minutes on the same day (median 3 minutes), 5 pairs about a day apart (20–26 hours).
- Truth: each surveyed point of the return recording, projected onto the outbound recording's surveyed path. 318 such points, including the 40 arrivals. The return's surveyed points lay at most 2.9 m from the outbound path.
- What the phone had on each leg: Wi-Fi scans every couple of seconds (median 22 out, 20 back; the survey phone had scan limits switched off), or 1–3 scans when limited to one per 30 s as store apps are; Bluetooth beacon readings every 2 s (median 12–13 per leg; 4 outbound and 6 return legs heard none); magnetometer at 50 Hz.

## Methods

Every method estimates how far along the recorded route the walker is, using only what was known at that moment.

- **Step count:** each detected step on the way back undoes one step of the way in.
- **Heading matching (earlier method):** also compares the compass heading with the recorded headings, and counts a step for less when it points off the route's direction. A second version uses heading only as a check.
- **Wi-Fi and Bluetooth:** each scan on the way back is compared with the scans recorded on the way in. How alike two scans are is turned into a likely distance, using a curve learned either in the other mall or from the ADJUST trips.
- **Magnetic field:** the reading is rotated into the world frame so it does not depend on which way the phone points, then compared with the reading recorded at the same point of the route on the way in.
- **Arrival error:** the error along the route at the moment the app says "arrived" (it believes under 2 m remain) or the moment the walker truly arrives, whichever comes first. Running ahead and lagging both count.

## Results

Arrival error, 40 trips. Intervals are 95 %, from a bootstrap over trips.

| Method | Median error, m | Within 5 m | Within 10 m | Over 15 m |
| --- | --- | --- | --- | --- |
| Earlier test: 2-D step tracking, straight-line error at the end | 7.8 | 28 % | 68 % | 10 % |
| Step count only | 2.7 [1.8, 3.9] | 78 % [62, 90] | 95 % [88, 100] | 5 % [0, 12] |
| Heading matching, earlier version | 5.3 [4.1, 6.7] | 45 % [30, 60] | 80 % [68, 92] | 5 % [0, 12] |
| Heading as a check only | 5.1 [4.4, 6.0] | 45 % [30, 60] | 88 % [78, 98] | 5 % [0, 12] |
| Heading check, phone turned by an unknown angle on the way back | 4.6 [3.9, 6.2] | 52 % [35, 68] | 82 % [70, 92] | 2 % [0, 8] |
| Steps + all Wi-Fi scans + beacons (store apps cannot scan this often) | 3.7 [2.7, 4.8] | 68 % [52, 82] | 90 % [80, 98] | 0 % |
| Steps + Wi-Fi every 30 s + beacons | 3.4 [2.6, 5.0] | 68 % [52, 80] | 98 % [92, 100] | 0 % |
| Steps + beacons only | 3.2 [2.6, 4.7] | 68 % [52, 80] | 98 % [92, 100] | 0 % |
| Steps + Wi-Fi every 30 s, no beacons | 2.8 [1.6, 3.7] | 78 % [62, 90] | 92 % [82, 100] | 2 % [0, 8] |
| Steps + magnetic field (possible on iPhone and Android) | 2.8 [1.8, 3.7] | 78 % [65, 90] | 95 % [88, 100] | 0 % |
| Steps + Wi-Fi 30 s + beacons + magnetic (Android, venue with beacons) | 3.6 [2.7, 4.3] | 68 % [52, 82] | 98 % [92, 100] | 0 % |
| Steps + Wi-Fi 30 s + magnetic (Android, no beacons) | 2.9 [1.8, 3.8] | 78 % [65, 90] | 98 % [92, 100] | 0 % |
| Heading check + magnetic | 4.8 [3.7, 6.1] | 55 % [40, 70] | 90 % [80, 98] | 5 % [0, 12] |
| Heading check + Wi-Fi 30 s + beacons + magnetic | 4.3 [3.8, 5.6] | 55 % [40, 70] | 95 % [88, 100] | 2 % [0, 8] |

Over all 318 surveyed points, not only arrivals, step count alone had a median error of 2.6 m [2.1, 3.2] with 78 % [69, 86] within 5 m. The sensor variants were between 2.2 and 2.5 m and 75–79 %.

The two halves differ, which shows how noisy 20 trips are:

| Half | Step count only: within 5 m at arrival | Steps + magnetic | Heading matching, earlier version |
| --- | --- | --- | --- |
| ADJUST (20 trips, used to choose settings) | 65 % [45, 85] | 70 % [50, 90] | 35 % [15, 55] |
| SCORE (20 trips, used for nothing) | 90 % [75, 100] | 85 % [70, 100] | 55 % [35, 75] |

Other findings:

- **Step counts differ between the two legs.** Return steps divided by outbound steps: median 0.99, but 0.84–1.10 for the middle 80 % of trips. The two worst misses (15 m and 17 m) were trips with 74 against 91 steps and 145 against 114.
- **Sensors may catch the rare big miss.** Errors over 15 m fell from 2 trips of 40 to none with magnetic field or beacons. Forty trips cannot establish this.
- **Route length:** step count was within 5 m on 75 % of the 28 trips under 60 m and 83 % of the 12 trips of 60–94 m. No sign of getting worse with length in this narrow range.
- **A day apart:** on the 5 pairs recorded a day apart, step count had a median arrival error of 0.6 m. Too few to say more.
- **Why the sensors add little** (measured on the ADJUST half): likeness of two Wi-Fi scans was 0.73 ± 0.23 at 0–2 m apart, 0.69 ± 0.23 at 10–12 m, 0.57 at 20–22 m and 0.31 at 40–42 m. The best-matching outbound Wi-Fi scan was a median 6.6 m from the true spot (within 5 m for 42 % of scans); for beacons 6.2 m. The magnetic field on the way back correlated 0.57 with the field recorded at the same spot on the way in (vertical component), against 0.17 for a spot 10 m away, with a typical difference of 5 microtesla at the same spot against 7 microtesla 10 m away. That is real but weak.

## What was tuned where

- The 40 trips were split at random into ADJUST and SCORE halves (the same split as the earlier test).
- Chosen on the ADJUST half only: step count as the base (it beat both heading versions there), the strength and form of the Wi-Fi, beacon and magnetic comparisons, and the likeness-to-distance curve for two of the three scan settings. The other curve came from the other mall, from recordings not used in any trip.
- The method list and all settings were fixed before the SCORE half was scored once. Nothing was changed afterwards.
- A first version of the arrival measure only penalised estimates that lag behind. It was replaced, after looking at the ADJUST half only, by the measure described above.
- Fixed random seeds; a re-run printed identical numbers.

## Limits

- Forty trips, 42–94 m one way, on single floors, in two malls. Error from step counting should grow in proportion to distance, so a 200 m route may be several times worse; this was not tested.
- The same surveyor, phone and way of holding it on both legs, usually minutes apart. A shopper who strolls in and hurries back, or pockets the phone, takes different steps. Step detection in a pocket or bag is untested.
- The "walk in" and "walk back" are two separate recordings that happen to cover the same route, not one continuous visit.
- Truth between surveyed points assumes steady walking, which adds a metre or two of uncertainty.
- The malls have many Wi-Fi access points and, in mall 1, many beacons. Most UK buildings have no beacons. iPhones cannot scan Wi-Fi at all; Android store apps get about one scan per 30 s.
- The test scores progress along the route only. It does not test whether spoken turn instructions would be clear, and it does not cover changing floors.

## Verdict

Route matching with Wi-Fi, Bluetooth or the magnetic field does **not** make "take me back" better than counting steps, on this evidence. But measured fairly, step counting along the recorded route already reaches within 5 m on about three trips in four and within 10 m on 19 in 20, for routes of about 50 m. It needs only the motion sensors every phone has, so it could work on iPhones and Android alike. The open risks are longer routes, pocket carrying and a different walking pace on the way back, all of which need new recordings to test.

## Reproduce

`<scratch>` stands for the temporary working folder used for this test; the scripts are not in the repository.

```bash
cd <scratch>/review2/take_me_back
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python prep.py        # selects the trips and collects sensor data (15 s)
python run.py tune    # chooses settings on the ADJUST half (75 s)
python run.py final   # scores every method (13 s); output saved as final.txt
python diag.py        # ADJUST-half diagnostics (3 s)
```
