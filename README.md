# Wi-Fi CSI Indoor Localisation

Comparing classical machine learning and deep learning for indoor positioning—and testing what happens when the transmitter is in a direction the model has not seen.

Final-year BSc Computer Science and Artificial Intelligence project at Queen Mary University of London, by Derek Li (2026).

## The problem

GPS is unreliable indoors. Wi-Fi Channel State Information (CSI) captures signal characteristics across antenna links and subcarriers that can act as location fingerprints. This project predicts reference-point locations from CSI amplitude measurements.

## What the project includes

- Python pipelines for MATLAB data conversion, amplitude processing, numerical cleaning and normalisation.
- Packet-window classification with k-nearest neighbours, SVM and Random Forest baselines.
- DeepFi-style, CNN, TCN and Transformer implementations using PyTorch.
- Evaluation using localisation error and threshold-based metrics.
- A separate direction-transfer experiment to probe distribution shift.
- A direction-adaptation experiment comparing source-only training with feature standardisation, CORAL, AdaBN, domain-adversarial training (DANN) and few-shot fine-tuning on the same held-out target data.
- Transmitter-angle estimation from antenna phase differences, calibrated at one direction and tested at the other.

## indoorpos: how well could a phone be positioned in your building?

A command-line tool that grew out of this project. It learns a building from recorded walks, measures its own accuracy on walks it never saw, and follows new recordings. It uses Wi-Fi, Bluetooth beacons, steps, the floor plan and the magnetic field. It runs on an ordinary computer. (The 4.1 m quoted below adds a Transformer. The tool's own method, nearest neighbours with step tracking, had a median error of 4.5 m in the same test.)

```sh
python -m pip install .
indoorpos try
```

`try` simulates a building and runs everything on it in about a minute, without a download. [The tool's page](docs/TOOL.md) explains how to use your own recordings.

## Towards mall navigation

The long-term goal is an indoor "GPS" for shopping malls. Tests on more public datasets showed that CSI fingerprints do not suit it. A fingerprint marks a spot, not an area: models recognised a spot 88 % of the time later in the same recording and failed half a metre away, and on a dataset surveyed every centimetre, fingerprints 3 cm apart were already mostly unrelated. Ordinary phone signals do much better. On held-out walks in 36 real malls, Wi-Fi and Bluetooth strength with step tracking gave a median error of 4.1 m in a typical mall, the right floor 99.7 % of the time and the right direction to a shop 88 % of the time. Malls with more Bluetooth beacons did better. Bluetooth beacons keep it working on a phone that rarely scans for Wi-Fi: its median error fell from 13.4 m to 5.9 m. Those walks were often recorded minutes after a survey walk, with more Wi-Fi scans than phones now allow, so they are the easy case. Few other phones have been tested so far, and later visits failed badly in two of twelve malls. See [the mall results](docs/MALL.md), which also explain how to run the interactive demo.

## Reported results

These figures come from the submitted project report. Re-runs with the corrected scripts gave higher Qiang errors; see below.

| Experiment | Model | Mean localisation error |
| --- | --- | --- |
| Qiang Lab, matched conditions | Tuned Transformer | 0.109 grid units |
| Qiang Meeting Room, matched conditions | Tuned Transformer | 0.040 grid units |
| Figshare, 30° training → −60° testing | Transformer | 1.686 m |

**Units.** The submitted report gave the two Qiang figures in metres, but the Qiang coordinates are survey-grid indices (Lab up to 21 × 23, Meeting Room up to 16 × 11), not metres. The scripts now report these errors in grid units. The spacing between grid points is not stated in the dataset; until it is confirmed, the Qiang errors should not be read as metres. The dataset's README gives the room sizes (Lab 13.5 × 11 m, Meeting Room 7 × 10 m), which imply a spacing of roughly half a metre. If the spacing is known, `deepfi_pipeline.py prepare --grid-spacing-m <spacing>` converts the coordinates to metres. Figshare coordinates come from transmitter distances in metres, so its errors are in metres.

**Model selection.** The tuning script used for the report ranked Transformer configurations by test error, and validated on windows drawn at random from the same recordings as training. Choosing a configuration by its test error makes that test error optimistic, and a random validation split sits next to near-identical training windows, so it says little about which checkpoint or configuration generalises. The scripts now rank by validation results only and, by default, validate on the last part of each recording (see [experiment instructions](docs/EXPERIMENTS.md#model-selection-and-validation)).

**Re-run on the Qiang data.** With the corrected scripts and five seeds, the same Transformer configuration gave mean errors of 0.238 grid units in the Lab and 0.139 in the Meeting Room, with 98.0 % and 97.2 % of windows classified correctly. Trained on the same part of each recording, the Transformer, SVM and Random Forest showed no clear difference, and the Transformer was better than k-NN. Shuffling the packets in each window made no neural model worse, so none of them gained from packet order.

**Recognising is not locating.** When whole reference points were left out of training, the best models were only 3–9 % better than always giving the same central answer, and the Transformer did not beat it in either room. Neighbouring points had almost as different signals as distant ones. The high accuracy shows that a model can recognise a recording from the same session, not that it can find a new position. See [the full results](docs/RESULTS.md#qiang-lab-and-meeting-room-matched-benchmark).

**The key finding:** strong performance on matched train/test conditions did not establish robustness to a new transmitter direction. The Figshare transfer result shows essentially no transfer: with distances of 1–5 m, a uniform random guess has a mean error of 1.6 m and always answering 3 m has 1.2 m, against 1.686 m for the Transformer.

**Correction: direction, not orientation.** The submitted report describes the Figshare experiment as a change of transmitter orientation. The dataset's readme and setup diagram show that 30° and −60° are the transmitter's direction (bearing) from the receiver. At each distance the transmitter therefore stood in two different places, 1.4 m apart at 1 m and 7.1 m apart at 5 m. The experiment tests distance estimation from an unseen direction. It does not test a device turned on the spot, and neither dataset used here can.

**Defects found in a later review.** The DeepFi-style baseline scored each reference point on a scale of its own, which cancelled the size of the reconstruction error; the submitted report's DeepFi-style figures used that rule. AdaBN, one of the adaptation methods below, took its statistics from batches of a single class. Both are fixed. The [direction results](docs/RESULTS.md#figshare-unseen-transmitter-direction) have been re-run, and the correction did not change their conclusion.

**Follow-up experiments.** Re-run with the current scripts, source-only models on amplitude features again performed near chance at the unseen direction (20–31 % accuracy, 20 % for guessing). Aligning the two directions without labels did not fix this reliably. A few labelled windows from the new direction did, but only within the same recordings. Estimating the transmitter's angle from antenna phases failed, probably because the receiver's phases jump by 180° between recordings. Each test has only five independent recordings. See [the full results](docs/RESULTS.md#figshare-unseen-transmitter-direction).

This is reference-point classification followed by coordinate mapping, not evidence of centimetre-level continuous positioning in an unseen building. Correct classifications produce exactly zero coordinate error. Mixed-direction results and direction-transfer results answer different questions and should not be combined into one accuracy claim.

## Pipeline

```mermaid
flowchart LR
    A[Public CSI datasets] --> B[Convert and clean amplitudes]
    B --> C[Prepare train/test data]
    C --> D[Packet windows]
    D --> E[Classical and deep models]
    E --> F[Reference-point prediction]
    F --> G[Coordinates and error metrics]
    G --> H[Compare matched and shifted conditions]
```

## Getting started

Use an isolated Python environment and install the dependencies:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

See [experiment instructions](docs/EXPERIMENTS.md) for dataset acquisition, preprocessing, training and evaluation commands. Run those commands from the repository root. The original instructions use Windows paths; adapt separators on other platforms.

Datasets, trained weights and generated results are not bundled. Full experiments require downloading the referenced datasets and may benefit from a GPU.

### Tests

```sh
python -m pip install pytest
python -m pytest tests
```

The tests build small synthetic datasets, so no download is needed. They cover data preparation (including MATLAB v7.3 files and `-inf` values), windowing, validation splits, tuning selection and units. They also train and evaluate every model script for a few epochs on CPU. They pass on Python 3.13 with PyTorch 2.16 on CPU. Passing tests show that the scripts run and handle these cases; they do not reproduce the reported results.

## Repository structure

- `src/`: data preparation, baselines and neural model scripts. `csi_common.py` and `csi_training.py` hold the helpers the scripts share.
- `tests/`: tests on synthetic data.
- `docs/EXPERIMENTS.md`: experimental workflow and command lines.
- `docs/RESULTS.md`: results of the Qiang benchmark, held-out-point, direction-adaptation and angle-estimation experiments.
- `docs/TOOL.md`: the `indoorpos` command and its file format.
- `docs/MALL.md`: other public datasets, positioning and directions in two real malls, and the demo.
- `docs/MODELS.md`: what each model does in the code, and the published work it builds on.
- `requirements.txt`: dependencies of all scripts. `pyproject.toml` installs `indoorpos`.

## Limitations and next steps

- Record every Qiang-style reference point again in a later session, and hold that session out for testing. The models did not usefully locate points without a recording, so more models on the same data are unlikely to help.
- For mall navigation, test many more phones and malls (see `docs/MALL.md`).
- Confirm the Qiang grid spacing (roughly half a metre, judging by the room sizes) from the dataset authors' papers before quoting any Qiang error in metres.
- The Qiang test split is the last 20 % of packets at each reference point, from the same session as training. Validate generalisation using capture/session-separated splits and unseen environments.
- Pin dependency versions.
- Preserve raw run metrics and seed/configuration records alongside future reproduced results.
- Record several sessions per distance and direction, with a phase calibration after each receiver restart, and hold out whole sessions for testing.
- Test real changes of device orientation, which needs new recordings.

## Licence

The code and documentation are under the [MIT licence](LICENSE). It does not cover the datasets, which are not included here and keep their owners' terms. MLoc states no licence, so do not share its files.

## Attribution and provenance

The experiments use the Qiang CSI and Figshare Intel 5300 datasets referenced in the experiment guide. The Qiang datasets are by X. Zhu and colleagues, who ask users to cite X. Zhu et al., "BLS-Location: a wireless fingerprint localization algorithm based on broad learning," *IEEE Transactions on Mobile Computing*, 22(1), 2023, and X. Zhu et al., "Intelligent fingerprint-based localization scheme using CSI images for Internet of Things," *IEEE Transactions on Network Science and Engineering*, 9(4), 2022. Dataset ownership and reuse conditions remain with their authors; datasets are not redistributed here. The DeepFi-style implementation should not be presented as the original authors’ implementation.

The submitted report acknowledges ChatGPT assistance with language refinement, discussion of Transformer hyperparameters and regularisation, and a progress bar. This portfolio README was also prepared with AI assistance. Reported findings remain attributed to the submitted report.
