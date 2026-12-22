# Results

- [Qiang Lab and Meeting Room: matched benchmark](#qiang-lab-and-meeting-room-matched-benchmark)
- [Figshare: unseen transmitter direction](#figshare-unseen-transmitter-direction)

# Qiang Lab and Meeting Room: matched benchmark

Run on 22 December 2026 with commit `e5ec7f1` and default settings on an NVIDIA RTX 4080. See [EXPERIMENTS.md](EXPERIMENTS.md#16-matched-benchmark-qiang-lab-and-meeting-room) for the commands. Errors are in survey-grid units, not metres.

## Summary

- All six models named the right reference point for 95–99 % of test windows, in the same recordings they were trained on.
- The results do not show the Transformer to be better than the classical models. No comparison with k-NN, SVM or Random Forest favoured it with a 95 % interval excluding zero. In the Meeting Room, the SVM was ahead on both measures.
- The Transformer was better than the TCN in both rooms, and better than the CNN in the Lab.
- Packet order did not help any neural model.
- Wrong answers were rarely near misses. On average they landed 71–95 % as far away as a random guess in the Meeting Room, and 90–106 % in the Lab.
- The Transformer's errors were higher than in the submitted report: 0.238 against 0.109 in the Lab, and 0.139 against 0.040 in the Meeting Room.

## Datasets

| | Meeting Room | Lab |
| --- | --- | --- |
| Reference points (one recording each) | 176 | 317 |
| Training / test packets | 211,200 / 52,800 | 380,400 / 95,100 |
| Training / validation / test windows | 19,008 / 2,112 / 5,280 | 34,236 / 3,804 / 9,510 |
| Accuracy of guessing | 0.0057 | 0.0032 |
| Mean error of a random guess | 7.08 | 11.58 |
| Mean error of the best constant answer | 5.22 | 8.48 |

## Accuracy and error

Intervals are 95 % and resample reference points. Results are averaged over five seeds, except k-NN and the SVM, which have no randomness.

### Meeting Room

| Model | Accuracy | Mean error | Mean error when wrong | Wrong answers at the nearest point |
| --- | --- | --- | --- | --- |
| SVM | 0.9869 [0.9765, 0.9956] | 0.0665 [0.0180, 0.1323] | 5.09 | 0 % |
| Random Forest | 0.9847 [0.9708, 0.9955] | 0.0837 [0.0183, 0.1729] | 5.47 | 1 % |
| Transformer | 0.9724 [0.9546, 0.9876] | 0.1393 [0.0578, 0.2401] | 5.05 | 3 % |
| CNN | 0.9722 [0.9549, 0.9863] | 0.1876 [0.0914, 0.3059] | 6.76 | 0 % |
| k-NN | 0.9720 [0.9545, 0.9867] | 0.1697 [0.0751, 0.2864] | 6.05 | 0 % |
| TCN | 0.9569 [0.9330, 0.9769] | 0.2261 [0.1156, 0.3644] | 5.25 | 5 % |

### Lab

| Model | Accuracy | Mean error | Mean error when wrong | Wrong answers at the nearest point |
| --- | --- | --- | --- | --- |
| Random Forest | 0.9859 [0.9760, 0.9940] | 0.1668 [0.0676, 0.2956] | 11.80 | 0 % |
| SVM | 0.9828 [0.9716, 0.9921] | 0.1808 [0.0875, 0.2929] | 10.48 | 0 % |
| Transformer | 0.9801 [0.9686, 0.9896] | 0.2375 [0.1223, 0.3787] | 11.97 | 0 % |
| k-NN | 0.9780 [0.9658, 0.9883] | 0.2689 [0.1509, 0.4091] | 12.24 | 1 % |
| TCN | 0.9574 [0.9407, 0.9712] | 0.5044 [0.3347, 0.6979] | 11.84 | 1 % |
| CNN | 0.9545 [0.9369, 0.9693] | 0.4994 [0.3294, 0.7010] | 10.97 | 1 % |

### Difference from the Transformer

Positive accuracy and negative error mean better than the Transformer. Bold intervals exclude zero. The intervals are not adjusted for the number of comparisons.

| Model | Meeting Room, accuracy | Meeting Room, mean error | Lab, accuracy | Lab, mean error |
| --- | --- | --- | --- | --- |
| k-NN | −0.0005 [−0.0130, +0.0115] | +0.0304 [−0.0441, +0.1151] | −0.0021 [−0.0102, +0.0058] | +0.0314 [−0.0683, +0.1303] |
| Random Forest | **+0.0123 [+0.0005, +0.0261]** | −0.0555 [−0.1429, +0.0238] | +0.0057 [−0.0022, +0.0137] | −0.0707 [−0.1876, +0.0442] |
| SVM | **+0.0145 [+0.0024, +0.0281]** | **−0.0728 [−0.1461, −0.0082]** | +0.0026 [−0.0051, +0.0103] | −0.0568 [−0.1455, +0.0315] |
| CNN | −0.0002 [−0.0130, +0.0118] | +0.0483 [−0.0303, +0.1363] | **−0.0257 [−0.0377, −0.0146]** | **+0.2618 [+0.1240, +0.4076]** |
| TCN | **−0.0155 [−0.0247, −0.0081]** | **+0.0868 [+0.0431, +0.1415]** | **−0.0227 [−0.0322, −0.0144]** | **+0.2668 [+0.1624, +0.3823]** |

The training data differs between the two groups, in both directions:

- The SVM and Random Forest used at most 200 packets per point. k-NN used all 1,200, and the neural models used 1,080.
- The neural models set aside the last 10 % of training packets for validation. The classical models trained on them. These packets are the closest in time to the test packets, so this could favour the classical models. The comparison should be repeated without them before calling the SVM better.

An interval that includes zero does not show that two models are equal.

## Packet order

Each model was compared with the same model trained and tested on windows whose packets were shuffled. A useful packet order would make the shuffled version worse.

| Model | Meeting Room, accuracy | Meeting Room, mean error | Lab, accuracy | Lab, mean error |
| --- | --- | --- | --- | --- |
| CNN | −0.0045 [−0.0116, +0.0011] | +0.0091 [−0.0379, +0.0605] | −0.0019 [−0.0060, +0.0020] | +0.0240 [−0.0278, +0.0775] |
| TCN | −0.0005 [−0.0071, +0.0062] | +0.0074 [−0.0275, +0.0437] | +0.0042 [+0.0002, +0.0082] | −0.0584 [−0.1125, −0.0057] |
| Transformer | −0.0001 [−0.0021, +0.0017] | +0.0004 [−0.0113, +0.0138] | +0.0004 [−0.0008, +0.0017] | −0.0075 [−0.0272, +0.0097] |

It never did. In the Lab the shuffled TCN was slightly better, by a margin small enough to be chance across this many comparisons. Shuffling only the test windows also changed nothing. The advantage of the Transformer over the CNN and TCN therefore does not come from modelling time. This covers windows of 10 packets from a fixed position, not longer windows or a moving device.

## Why the two rooms differ

Mean error is the share of wrong answers times how far away they land.

| | Meeting Room | Lab | Lab ÷ Meeting Room |
| --- | --- | --- | --- |
| Transformer, wrong answers | 2.8 % | 2.0 % | 0.7 |
| Transformer, mean error when wrong | 5.05 | 11.97 | 2.4 |
| Mean error of a random guess | 7.08 | 11.58 | 1.6 |

The Transformer was wrong less often in the Lab, but its wrong answers landed farther away. Most models had a similar or lower share of wrong answers in the Lab; the CNN and SVM had a higher one. The larger grid accounts for much of the gap in mean error. The Lab was not simply harder, and the two rooms' grids may also have different spacing.

## What the wrong answers suggest

If models had learnt how the signal changes across the room, mistakes should tend to fall on neighbouring points. At most 5 % did, where random wrong answers would give about 2 % in the Meeting Room and 1 % in the Lab.

So these scores show that a model can recognise a recording it has seen part of. They do not show that it has learnt where that recording was made. There are two possible reasons, and one recording per point cannot separate them:

- Wi-Fi signals change over a few centimetres, so neighbouring points may share little.
- Each recording may carry its own marks, such as receiver gain, that have nothing to do with position.

## Comparison with the submitted report

| Room | Report | Re-run, mean of 5 seeds | Range over seeds |
| --- | --- | --- | --- |
| Lab | 0.109 | 0.238 | 0.171–0.282 |
| Meeting Room | 0.040 | 0.139 | 0.074–0.221 |

Both reported figures are lower than every seed of the re-run. Several things changed: the report chose its configuration by test error and validated on random windows, and data preparation has since been corrected. This run does not show how much each contributed. The re-run uses the report's chosen configuration, so any advantage from choosing it on the test data remains.

## What would settle it

- Repeat the classical models without the validation packets.
- Hold out whole reference points and measure how close the predictions land. This needs no new data and tests directly whether the models learn position.
- Record every point again on another day and test on that session.

# Figshare: unseen transmitter direction

Run on 22 December 2026 with commit `1fa63cc` and default settings on an NVIDIA RTX 4080. See [EXPERIMENTS.md](EXPERIMENTS.md) sections 14 and 15 for the commands and [MODELS.md](MODELS.md) for the methods.

## Direction summary

- With amplitude features, as in the submitted report, models trained at one transmitter direction did not estimate distance usefully at another. Source-only accuracy was 20–31 %, against 20 % for guessing.
- Aligning the two directions without labels did not fix this reliably.
- A few labelled target windows raised accuracy to 60–100 %, but they came from the same recordings as the test data.
- Adding antenna phase lowered the error in several unlabelled TCN and k-NN runs. With five test recordings, this could be luck.
- Angle estimation failed. The receiver's antenna phases appear to jump by 180° between recordings, which the method does not allow for.

## How much five recordings can show

There is one recording for each distance and direction, so each transfer test has five independent recordings, not 12,500 independent windows. Models often gave one answer for a whole recording, so accuracy tends to move in steps of 20 %. The ± values below cover the training seed only, not this uncertainty.

If each recording received one answer and the five distances were assigned to them at random, one time in four (26 %) at least two would be right, and 14 % of the time the mean error would be 1.03 m or lower. Many methods were compared, so some scores of this kind are expected by chance.

## Distance at an unseen direction

Mean error in metres over seeds 0, 1 and 2 (± standard deviation), with accuracy in brackets. k-NN runs once. References: uniform guess 1.600 m (0.200), always answering 3 m 1.200 m.

### 30° to −60°

| Method | TCN | TCN + antenna phase | CNN | Transformer |
| --- | --- | --- | --- | --- |
| Source only | 1.561 ± 0.170 (0.254) | 1.756 ± 0.307 (0.145) | 1.400 ± 0.001 (0.200) | 1.527 ± 0.079 (0.308) |
| Standardise | 2.150 ± 0.253 (0.100) | 1.033 ± 0.282 (0.486) | 1.670 ± 0.227 (0.240) | 1.713 ± 0.156 (0.379) |
| CORAL | 2.092 ± 0.180 (0.063) | 1.175 ± 0.093 (0.377) | 1.414 ± 0.070 (0.189) | 2.118 ± 0.078 (0.106) |
| AdaBN | 1.476 ± 0.179 (0.323) | 1.209 ± 0.053 (0.397) | 1.704 ± 0.248 (0.245) | – |
| DANN | 1.586 ± 0.325 (0.240) | 1.361 ± 0.538 (0.236) | 1.039 ± 0.651 (0.427) | 1.600 ± 0.200 (0.200) |
| Few-shot, 1 window | 0.532 ± 0.012 (0.821) | 0.585 ± 0.304 (0.798) | 0.156 ± 0.086 (0.942) | 0.551 ± 0.070 (0.814) |
| Few-shot, 10 windows | 0.498 ± 0.070 (0.831) | 0.417 ± 0.041 (0.854) | 0.138 ± 0.081 (0.953) | 0.533 ± 0.091 (0.820) |
| Few-shot, 50 windows | 0.253 ± 0.149 (0.908) | 0.252 ± 0.054 (0.909) | 0.123 ± 0.159 (0.958) | 0.352 ± 0.204 (0.877) |
| Oracle | 0.000 ± 0.000 (1.000) | 0.000 ± 0.000 (1.000) | 0.001 ± 0.001 (0.999) | 0.000 ± 0.000 (1.000) |

### −60° to 30°

| Method | TCN | TCN + antenna phase | CNN | Transformer |
| --- | --- | --- | --- | --- |
| Source only | 1.400 ± 0.000 (0.200) | 1.085 ± 0.335 (0.395) | 1.400 ± 0.000 (0.200) | 1.400 ± 0.000 (0.200) |
| Standardise | 1.726 ± 0.062 (0.400) | 0.808 ± 0.353 (0.531) | 1.368 ± 0.113 (0.428) | 1.742 ± 0.054 (0.399) |
| CORAL | 2.377 ± 0.141 (0.048) | 0.853 ± 0.309 (0.483) | 1.528 ± 0.096 (0.388) | 2.147 ± 0.113 (0.155) |
| AdaBN | 1.938 ± 0.253 (0.243) | 1.343 ± 0.599 (0.333) | 1.588 ± 0.253 (0.271) | – |
| DANN | 1.568 ± 0.308 (0.333) | 1.667 ± 0.902 (0.200) | 1.704 ± 0.103 (0.202) | 1.551 ± 0.446 (0.240) |
| Few-shot, 1 window | 0.820 ± 0.529 (0.649) | 0.000 ± 0.001 (1.000) | 0.279 ± 0.327 (0.858) | 0.796 ± 0.440 (0.596) |
| Few-shot, 10 windows | 0.252 ± 0.214 (0.843) | 0.000 ± 0.000 (1.000) | 0.124 ± 0.083 (0.938) | 0.504 ± 0.028 (0.698) |
| Few-shot, 50 windows | 0.205 ± 0.176 (0.881) | 0.000 ± 0.000 (1.000) | 0.174 ± 0.161 (0.918) | 0.469 ± 0.041 (0.731) |
| Oracle | 0.000 ± 0.000 (1.000) | 0.000 ± 0.000 (1.000) | 0.011 ± 0.009 (0.996) | 0.000 ± 0.000 (1.000) |

### k-NN

| Method | 30° to −60°, amplitude | with antenna phase | −60° to 30°, amplitude | with antenna phase |
| --- | --- | --- | --- | --- |
| Source only | 1.599 (0.266) | 1.183 (0.401) | 1.400 (0.200) | 0.829 (0.571) |
| Standardise | 2.323 (0.001) | 0.667 (0.579) | 1.950 (0.200) | 1.400 (0.400) |
| CORAL | 2.018 (0.082) | 1.199 (0.359) | 1.811 (0.181) | 1.255 (0.400) |
| Oracle | 0.000 (1.000) | 0.000 (1.000) | 0.000 (1.000) | 0.000 (1.000) |

### Reading these tables

- **Amplitude, no target labels.** Only one average beats 1.2 m: DANN with the CNN from 30° to −60°, where the three seeds gave 1.598, 0.324 and 1.194 m. A mean error of 1.400 m with 20 % accuracy is what always answering 2 m or 4 m gives.
- **Antenna phase.** TCN with standardising is the only unlabelled method whose average beats 1.2 m in both directions, but one seed in each is above it. k-NN with standardising gives 0.667 m one way and 1.400 m the other. This is a lead to test on new recordings, not a finding.
- **Few-shot.** One window is 10 packets, or 4 ms. It comes from the recording that is then used for testing, so a model can succeed by recognising the recording. The oracle's perfect score has the same limit. Neither shows that a calibration would last to a later session.
- **Sensitivity.** An earlier run with a different checkpoint rule changed some unlabelled results considerably, for example the CNN with standardising from 1.298 m to 1.670 m (30° to −60°). The conclusions above were the same.

## Transmitter angle

Mean absolute error in degrees over the five recordings at the unseen direction. The order in which the antennas are numbered is not documented, so both are shown.

| Calibrated at | Antenna order +1 | Antenna order −1 | Uncalibrated | Always answering 0° |
| --- | --- | --- | --- | --- |
| 30° | 38.0 | 74.6 | 70.7 | 60.0 |
| −60° | 27.9 | 36.5 | 43.8 | 30.0 |

The calibrated estimates were also 29–57° off on later parts of the calibration recordings. The method therefore failed, including where a target error looks low.

### Why it failed

The method assumes that each antenna adds a constant phase in every recording. The measured phases contradict this. Phase of antennas 2 and 3 relative to antenna 1, in degrees, worked out from the reported offsets:

| Direction | Antenna | 1 m | 2 m | 3 m | 4 m | 5 m |
| --- | --- | --- | --- | --- | --- | --- |
| 30° | 2 | −151 | −157 | −160 | 11 | 39 |
| 30° | 3 | 100 | 128 | −66 | −69 | 140 |
| −60° | 2 | 138 | −10 | −11 | 140 | −8 |
| −60° | 3 | 13 | −21 | 74 | −31 | −27 |

In the first three rows the values form two groups about 180° apart. If 180° jumps are ignored, each of those rows lies within about 40°. The fourth row does not show this clearly. The Intel 5300 is known for it: Zubow, Gawłowicz and Dressler ([arXiv:2005.03755](https://arxiv.org/abs/2005.03755)) cite earlier work that found its phase offsets take two possible values.

Two cautions:

- This pattern was found after seeing the results, in ten recordings. It is a likely explanation, not a tested one.
- Allowing for the jumps would not give a unique angle. With antennas half a wavelength apart, a 180° jump makes −60° look the same as about 8°, and 30° the same as −30°. Resolving that needs a known phase state, for example from a calibration signal each time the receiver restarts.

The jumps also affect the distance results that use antenna phase. A jump marks a recording, not a distance, so it can make recordings easier to tell apart in the few-shot and oracle tests, and matching jumps can help or hurt transfer by chance.

## What would settle the direction question

New recordings, rather than more models on these ten: several separate sessions for each distance and direction, more than two directions, and a phase calibration after each receiver restart. Whole sessions should be held out for testing.
