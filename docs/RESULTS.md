# Results: unseen transmitter direction (Figshare)

Run on 22 December 2026 with commit `1fa63cc` and default settings on an NVIDIA RTX 4080. See [EXPERIMENTS.md](EXPERIMENTS.md) sections 14 and 15 for the commands and [MODELS.md](MODELS.md) for the methods. The Qiang experiments have not been re-run.

## Summary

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

## What would settle it

New recordings, rather than more models on these ten: several separate sessions for each distance and direction, more than two directions, and a phase calibration after each receiver restart. Whole sessions should be held out for testing.
