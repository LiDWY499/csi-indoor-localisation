# Test: can Wi-Fi CSI tell an empty room from a person standing or sitting still?

*Test notes prepared with AI assistance on 24 December 2026.*

*Own test on a public dataset, run on 24 December 2026. Nothing here comes from a vendor or a paper's claims; the numbers are from scripts listed at the end.*

## Summary

1. A public dataset with the right recordings exists and could be read from here: **EHUNAM** (figshare). We used 232 one-minute recordings from 8 sessions in 5 rooms: empty room, one person standing, one person seated (two rooms only) and one person walking.
2. **A stored "fingerprint" of the room does not work as a presence sensor.** A classifier on the mean signal strength of each subcarrier (the style of this project's existing CSI models) scored 90–99 % on later parts of the recordings it was trained on, 72–76 % on other recordings from the same hour, and **chance (about 50 %) three days later or in another room**.
3. **Features that only measure change within a 10-second window do work.** They found a standing person with 96–97 % balanced accuracy on other recordings of the same session and **94–95 % three days later in the same room** (one room, two days, five people).
4. **Between rooms the signal is still there but the threshold is not.** Within every room the change features ranked windows almost perfectly (AUC 0.99), yet a rule learned in other rooms scored only 76–84 %. Telling the sensor once when the room is empty raised this to **91 % for standing and 95 % for seated** people (seated: two rooms only). With an empty-room baseline that was three days old, it was 89 %, and one empty window in five was called occupied.
5. **This shows the approach is plausible, not that a product would be reliable.** It is one dataset, with Raspberry Pi receivers (not ESP32 or Intel 5300), one-minute recordings, seven volunteers, and only one room recorded on two days. Nothing here tests hours of sitting, pets, fans, or people moving behind a wall.

## The question

The project's own results say that CSI fingerprints of a *place* stop matching within minutes. A presence sensor built the same way (train a classifier on "empty" against "occupied" signal patterns) could fail for the same reason. A method that looks only at how much the signal changes over a few seconds needs no stored picture of the room. The test compares the two kinds of method on the same recordings.

## Datasets found

| Dataset | Where | Empty room and still person? | Readable from here? | Used |
| --- | --- | --- | --- | --- |
| **EHUNAM**, "a WiFi CSI-based dataset for human and machine sensing" (data descriptor in Scientific Data, 2025; data DOI 10.6084/m9.figshare.28541225; CC BY) | figshare | **Yes.** Empty, standing, walking and jumping in all eight sessions of its first campaign; seated in two of them. The whole dataset covers eight environments and several days. | Yes. One 77.7 GB archive; single recordings were fetched with HTTP range requests. | **Yes** |
| "Dataset for Room-Level Occupancy Estimation via Wi-Fi CSI on ESP32 Nodes" (DOI 10.6084/m9.figshare.34809009, October 2026): 250 hours, three rooms of a home and a small office | figshare | Probably (occupancy labels) | **No.** The files are under embargo until 31 December 2036; only the description is public. | No |
| "Wireless sensing dataset for human activity recognition" from the OPERA project (DOI 10.6084/m9.figshare.20444538): Intel 5300, three rooms, 1,000 packets a second | figshare | **No empty room.** Its "noactivity" label is a person at rest. | Yes (8.6 GB) | No. It cannot answer this question. It could test still against moving. |
| Crowd-counting CSI item, DOI 10.6084/m9.figshare.31306652 | figshare | – | Only the paper's figures are in it, no data. | No |
| Padova 80 MHz CSI dataset (arXiv 2305.03170): empty room, sitting still and standing still in seven environments (read directly from the paper) | IEEE DataPort | Yes | **No**, host blocked | No |
| ESP32 through-wall presence dataset, Zenodo record 8021099; Intel CSI presence dataset, Zenodo record 3677366; two occupancy datasets on IEEE DataPort (known only from search summaries) | Zenodo, IEEE DataPort | Presence labels; whether the person is still was not checked | **No**, hosts blocked | No |
| Sample data in the ESPectre and Espressif esp-csi GitHub repositories | GitHub | Not checked, because EHUNAM already fitted | Yes | No |

The EHUNAM paper itself could not be read (www.nature.com answered "503 Service Unavailable" during the session). The labels were therefore decoded from the dataset's own summary sheet and from the original Spanish file names it lists: *Vacío* = empty, *De pie* = standing, *Sentado* = seated, *Andar* = walking, *Saltar* = jumping. The files do not say whether the standing volunteers were told to keep still. Their signal change sits between empty and walking, as expected for someone standing in place.

## The recordings used

Campaign "MC1" of EHUNAM. Receivers are Raspberry Pi boards with a Broadcom bcm43455c0 Wi-Fi chip and the Nexmon CSI extractor, on 5 GHz channel 40. Each recording lasts 60 seconds.

| Session (set name) | Room | Date in the summary sheet | Channel width, packets a second | Empty | Standing | Seated | Walking |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MC1-01A | Basement, day 1 | 21 Oct | 20 MHz, about 10 | 10 takes | 5 | – | 5 |
| MC1-02A | Basement, day 2 | 24 Oct | 20 MHz, about 20 | 10 | 5 | – | 5 |
| MC1-01B | Basement, day 1 | 21 Oct | 80 MHz, about 1,000 | 6 | 5 | – | 5 |
| MC1-02B | Basement, day 2 | 24 Oct | 80 MHz, about 800 | 6 | 5 | – | 5 |
| MC1-03 | Laboratory | 6 Jul 2023 | 80 MHz, about 1,000 | 6 | 4 usable of 5 | – | 4 usable of 5 |
| MC1-04 | Storage room | 6 Jul 2023 | 80 MHz, about 1,000 | 6 | 3 usable of 5 | – | 5 |
| MC1-05 | Classroom | 16 Jan 2024 | 80 MHz, about 1,000 | 6 | 6 | 6 | 6 |
| MC1-06 | Office | 17 Jan 2024 | 80 MHz, about 1,000 | 6 | 6 | 6 | 6 |

- A "take" is one 60-second recording of one situation: one volunteer standing, or the room empty. Takes are the independent units. In total: 56 empty, 39 standing, 12 seated and 41 walking takes.
- The two 20 MHz sessions were recorded by three receivers at once, so each take gives three files (120 files). For the 80 MHz sessions only receiver 1 was downloaded (112 files, 4.75 GB), and 6 of the 9–11 empty takes per session. Thirty jumping files were downloaded and not used.
- Seven volunteers in all (five to six per session).
- The summary sheet dates the two basement days in 2024 and the original file names say 2022. Either way they are three days apart.
- Empty takes were spread through each session, some within minutes of the standing takes.
- **Traffic stalled when a person was in two rooms.** In the laboratory and the storage room, packets stopped for 71 and 97 of the 300 seconds of standing recordings, and for under one second in total during empty ones. Windows with stalls were left out (16 of 30 standing windows kept in the laboratory, 9 of 30 in the storage room), and the packet rate was not used as a clue. A purpose-built sensor would send its own packets at a fixed rate.

## How the test was done

**Preparation.** Guard and centre subcarriers hold spurious values in these captures and were dropped (55 subcarriers kept at 20 MHz, 241 at 80 MHz). Each packet was divided by its own mean amplitude, which removes the receiver's gain steps. The signal was then sampled at 10 Hz by taking the single packet nearest each tenth of a second, so that the noise in a sample does not depend on how busy the link was. Windows are 10 seconds long and do not overlap.

**Detector A, fingerprint.** The mean amplitude of every subcarrier over the window: what the room "looks like". Classified with k-nearest neighbours (k = 5, distance-weighted) and a Random Forest (200 trees), after standardising with training statistics.

**Detector B, change only.** Four numbers per window that say nothing about what the room looks like: how much the amplitudes vary over the window; the share of that variation between 0.1 and 0.5 Hz (the breathing band); how much of it is shared by all subcarriers; and the ratio of slow to sample-to-sample variation. Classified with one threshold on the first number, or a logistic model on all four.

**Five tests, from easy to hard.**

1. Later part of the same recordings: train on seconds 0–40, test on 40–60.
2. Other recordings of the same session: whole takes held out, five folds.
3. Other day, same room: train on one basement day, test on the other (both directions, both channel widths).
4. One other room: train on one session, test on a session in a different room (28 pairs, 80 MHz).
5. All other rooms together: train on every other room, test on the room left out (80 MHz).

Thresholds, scaling and models were always fitted on the training side only. The window length was fixed at 10 s beforehand; 5 s and 20 s are shown as a check.

**Scores.** *Balanced accuracy* is the mean of "person found" and "empty called empty", so 50 % is chance. *AUC* says how well the detector's score ranks occupied windows above empty ones inside the test session, whatever the threshold (1.0 is perfect, 0.5 is chance). Intervals are 95 % intervals from a bootstrap over takes, not over windows.

## Results: empty against standing still

| Test | A fingerprint, k-NN | A fingerprint, Random Forest | B change, one threshold | B change, logistic | Test takes |
| --- | --- | --- | --- | --- | --- |
| **20 MHz, basement** | | | | | |
| 1 same recordings, later part | 90 % [86, 95] | 92 % [88, 97] | 93 % [88, 98] | 97 % [95, 99] | 30 |
| 2 other recordings, same session | 72 % [62, 81] | 72 % [63, 80] | 92 % [85, 97] | **96 % [91, 99]** | 30 |
| 3 other day, same room | 52 % [46, 59] | 48 % [44, 52] | 74 % [67, 81] | **95 % [90, 98]** | 30 |
| **80 MHz, five rooms** | | | | | |
| 1 same recordings, later part | 97 % [94, 100] | 99 % [97, 100] | 98 % [95, 100] | 96 % [90, 100] | 64 |
| 2 other recordings, same session | 72 % [64, 82] | 76 % [69, 85] | 94 % [90, 98] | **97 % [93, 99]** | 65 |
| 3 other day, same room | 50 % [50, 50] | 52 % [42, 64] | 69 % [61, 75] | **94 % [87, 99]** | 22 |
| 4 one other room | 49 % [47, 50] | 49 % [47, 50] | 69 % [67, 70] | 76 % [74, 77] | 28 pairs |
| 5 all other rooms together | 51 % [46, 57] | 43 % [38, 48] | 83 % [79, 88] | 84 % [80, 88] | 65 |

AUC of the logistic change detector was 0.97–1.00 in every row, including rows 4 and 5. AUC of the fingerprint detectors fell from 0.98–1.00 (test 1) to about 0.8 (test 2) and to between 0.3 and 0.55 (tests 3–5).

Reading this:

- The drop from test 1 to test 2 for the fingerprint is the same pattern this project found for positioning: the model recognises a recording, not the situation.
- In tests 4 and 5 the change detector still separates occupied from empty windows inside each room (AUC 0.99–1.00), but each room has its own quiet level, so a threshold from elsewhere lands in the wrong place. In test 5 the laboratory scored 50 % and the classroom 77 %, against 87–99 % for the other four sessions.
- Intervals for test 4 are too narrow: the same six test sessions are reused across the 28 pairs.

## Results: with an empty-room baseline

Here every session is described relative to its own empty recordings: half of the empty takes set the baseline and are then not scored. The rules are still learned elsewhere. "Fingerprint distance" is the fingerprint idea in its most natural form: how far the window is from the room's empty fingerprint.

| Empty against standing still | A fingerprint distance from baseline | B change relative to baseline, one threshold | B change, logistic | Person found / empty called empty (logistic) |
| --- | --- | --- | --- | --- |
| 6 own baseline, rules from the other rooms (six sessions, 47 test takes) | 69 % [61, 79] | 86 % [79, 93] | **91 % [88, 96]** | 98 % / 85 % |
| 7 own baseline, rules from the other day (basement, 36 test takes) | 48 % [41, 54] | 94 % [90, 98] | **98 % [97, 100]** | 99 % / 98 % |
| 8 baseline from three days earlier (basement, 52 test takes) | 49 % [48, 51] | 71 % [66, 76] | **89 % [85, 93]** | 99 % / 80 % |

In test 6 the worst session scored 73 % (basement, day 1) and the others 88–100 %.

## Results: seated and walking

Seated people were recorded in the classroom and the office only (12 takes), so these numbers are thin.

| Empty against seated (logistic change detector) | Balanced accuracy | Person found / empty called empty |
| --- | --- | --- |
| 2 other recordings, same session | 95 % [90, 99] | 91 % / 98 % |
| 4 one other room | 68 % [65, 71] | 42 % / 93 % |
| 5 all other rooms together | 78 % [73, 83] | 58 % / 98 % |
| 6 own empty baseline, rules from the other rooms | 95 % [89, 100] | 89 % / 100 % |

A seated person changes the signal less than a standing one. In the classroom, seated windows were barely above empty ones, and without a baseline only 25 % of them were found there (91 % in the office). The fingerprint detectors were at 50–70 % in all seated tests beyond test 1.

| Empty against walking (logistic change detector) | Balanced accuracy |
| --- | --- |
| 2 other recordings, same session | 100 % [99, 100] (both channel widths) |
| 3 other day, same room | 94 % [92, 96] at 20 MHz, 93 % [89, 97] at 80 MHz |
| 5 all other rooms together | 81 % [79, 83] |
| 6 own empty baseline, rules from the other rooms | 94 % [90, 97] |

Walking is easy within a session, as expected. Across rooms it has the same threshold problem.

## Check: window length

Balanced accuracy of the logistic change detector, empty against standing. The fingerprint Random Forest stayed within 43–56 % in tests 3–5 at every length.

| Test | 5 s | 10 s | 20 s |
| --- | --- | --- | --- |
| 20 MHz, 2 other recordings | 93 % | 96 % | 96 % |
| 20 MHz, 3 other day | 87 % | 95 % | 94 % |
| 80 MHz, 2 other recordings | 95 % | 97 % | 97 % |
| 80 MHz, 3 other day | 91 % | 94 % | 95 % |
| 80 MHz, 5 all other rooms | 84 % | 84 % | 85 % |

## What this does and does not show

It supports three design points for a "is anyone here, even still?" sensor:

- decide from change over about ten seconds, not from a stored picture of the room;
- send or receive packets at a steady rate of its own;
- re-learn the room's quiet level whenever the room is known to be empty, because a three-day-old baseline already produced false alarms.

It also shows that this project's existing CSI models are the wrong kind for the job. They are fingerprint classifiers, and fingerprints failed here exactly as they failed for positioning. What carries over is the data handling and the habit of testing on held-out recordings, days and rooms.

Limits:

- One dataset and one hardware type (Raspberry Pi with Nexmon). ESP32 boards and the Intel 5300 card used elsewhere in the project were not tested.
- Recordings last one minute. A person sitting still for an hour, asleep, or behind furniture was not tested. Only 12 seated takes exist.
- Seven volunteers; 56 empty and 39 standing takes in all. Only one room has two days, three days apart, and it is not known whether the receivers stayed in place between them.
- No pets, fans, heating, moving machines or people in the next room. All of these also change the signal and would cause false alarms.
- "Empty" means what the dataset authors labelled empty; whether anyone stood near the door is unknown.
- Windows with stalled traffic were dropped in two rooms, which may have removed harder cases.
- For test 2 the AUC pools five folds after putting each fold's scores on a common rank scale, so it is approximate; balanced accuracy is exact.
- Whether existing open-source projects already do this was not checked here.

## How to reproduce

Scripts: `<scratch>/review2/csi_presence/`. Data: `<scratch>/ds/csi_presence/` (4.5 GB of recordings in `ehunam/`, prepared 10 Hz signals in `cache4/`, the dataset's summary sheet in `meta/`). `<scratch>` stands for the temporary working folder used for this test; neither the scripts nor the data are in the repository. One extra package was installed: `inflate64`, because the archive uses Deflate64.

```bash
cd <scratch>/review2/csi_presence
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=<scratch>/ds/csi_presence
python -I select_files.py $D/meta/ehunam_summary.xlsx    # writes small.txt (150 files) and big.txt (112 files)
python -I fetch.py $D/ehunam small.txt 4                 # about 1 minute
python -I fetch.py $D/ehunam big.txt 3                   # about 3 minutes, 4.75 GB
python -I prep.py small.txt big.txt                      # about 50 s
python -I analyze.py 10                                  # main tables, about 100 s; also 5 and 20
python -I calibrate.py                                   # empty-baseline tests, about 10 s
python -I per_session.py                                 # one line per room
```

Outputs kept beside the scripts: `out_10s.txt`, `out_5s.txt`, `out_20s.txt`, `results_10s.json`, `results_5s.json`, `results_20s.json`, `results_calibrated.json`. Random seeds are fixed.
