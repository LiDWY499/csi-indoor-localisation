# CSI Localisation Project

This repository contains the code used for the CSI indoor localisation experiments. It supports Qiang Lab/Meeting Room experiments, classical baselines, DeepFi-style models, CNN, TCN, tuned Transformer models, and the Figshare Intel 5300 direction-robustness benchmark.


## Repository structure

```text
csi-indoor-localisation/
├── README.md
├── requirements.txt
├── docs/
│   ├── EXPERIMENTS.md
│   ├── MODELS.md                     model descriptions and references
│   ├── RESULTS.md                    benchmark, direction and angle results
│   └── MALL.md                       mall positioning, navigation and other datasets, with commands
├── src/
│   ├── csi_common.py                 shared cleaning, scaling, windows, splits, metrics
│   ├── csi_training.py               shared training and evaluation loop for the neural models
│   ├── convert_qiang_dataset.py
│   ├── figshare_intel5300_prepare.py
│   ├── deepfi_pipeline.py
│   ├── classical_csi_baselines_windowed.py
│   ├── cnn_csi_windowed.py
│   ├── tcn_csi_windowed.py
│   ├── transformer_csi_windowed.py
│   ├── transformer_csi_tuned.py
│   ├── matched_benchmark.py          all models on one dataset (section 16)
│   ├── mall_data.py, mall_positioning.py, mall_navigation.py, mloc_benchmark.py, uji_benchmark.py, csi_extra_datasets.py   (see MALL.md)
│   ├── held_out_points.py            locating points left out of training (section 17)
│   ├── direction_adaptation.py       direction-adaptation experiment (section 14)
│   └── angle_estimation.py           transmitter angle from antenna phases (section 15)
└── tests/                            tests on synthetic data (python -m pytest tests)
```

The model classes are unchanged from the submitted version, so checkpoints trained with it still load. Processed `.npz` files made by the submitted version should be prepared again: the old Lab preparation turned 71 of the 90 features into NaN (the scripts now refuse such files), and old files carry no coordinate unit or recording ids.


## 1. Setup

Open Windows Command Prompt in the project folder.

```bat
cd path\to\csi-indoor-localisation
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For an NVIDIA GPU, install a CUDA-enabled PyTorch build from the official PyTorch selector if `torch.cuda.is_available()` returns `False`.

```bat
python -c "import torch; print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

## 2. Download datasets

### 2.1 Qiang CSI dataset

Download the Qiang CSI dataset repository from GitHub:

```text
https://github.com/qiang5love1314/CSI-dataset
```

Place it under:

```text
path\to\csi-indoor-localisation\CSI-dataset
```

The Qiang dataset contains the Lab and Meeting Room scenarios. The raw files are named like `coordinate715.mat`, where the coordinate code is converted into x/y position by `convert_qiang_dataset.py`.

### 2.2 Figshare Intel 5300 dataset

Download the Figshare dataset:

```text
https://figshare.com/articles/dataset/WiFi_CSI_dataset_for_device-to-device_localization/20943706
```

Extract the 10 `.mat` files into:

```text
path\to\csi-indoor-localisation\figshare_intel5300\wifi_csi_data_loc
```

Expected filenames include:

```text
loc_30deg_1m.mat
loc_30deg_2m.mat
...
loc_minus60deg_5m.mat
```

## 3. Prepare Qiang Lab and Meeting Room data

Convert the downloaded Qiang layout into one folder per reference point.

```bat
python src\convert_qiang_dataset.py --src "CSI-dataset\Lab Dataset" --dst data\qiang_lab_converted --copy
python src\convert_qiang_dataset.py --src "CSI-dataset\Meeting Room Dataset" --dst data\qiang_meeting_converted --copy
```

Prepare processed `.npz` files.

```bat
python src\deepfi_pipeline.py prepare --raw-root data\qiang_lab_converted --out-dir runs\lab_prepared --train-ratio 0.8
python src\deepfi_pipeline.py prepare --raw-root data\qiang_meeting_converted --out-dir runs\meeting_prepared --train-ratio 0.8
```

Coordinate units. The folder names hold survey-grid indices, not metres, so errors are reported in grid units (`mean_error_grid` and so on). The dataset does not state the distance between grid points. If you know it, add `--grid-spacing-m <metres>` to `prepare`, and errors are reported in metres (`mean_error_m`). Do not guess the spacing.

Other behaviour to know:

- `-inf` values occur in 34 Lab files. Each is set to its feature's training minimum before scaling.
- Each source file is one recording. Its id is saved as `rec_train`/`rec_test`, and packet windows never span two recordings.
- The test split is the last `1 - train-ratio` of packets at each reference point, recorded in the same session as the training packets.
- `convert_qiang_dataset.py` skips files it has already converted, so running it twice does not duplicate recordings.

Check processed shapes.

```bat
python -c "import numpy as np; d=np.load(r'runs\lab_prepared\processed_dataset.npz'); print(d['X_train'].shape, d['X_test'].shape, len(set(d['rp_train'].tolist())))"
python -c "import numpy as np; d=np.load(r'runs\meeting_prepared\processed_dataset.npz'); print(d['X_train'].shape, d['X_test'].shape, len(set(d['rp_train'].tolist())))"
```

## Model selection and validation

The CNN, TCN and Transformer scripts hold out part of the training windows for validation. That validation set chooses the saved checkpoint and, in `tune`, the configuration.

- `--val-split block` (default): the last `--val-ratio` of windows in each recording. Validation is then later in time than training.
- `--val-split random`: windows drawn at random within each class, as in the submitted version. Use this only to compare with earlier results.

`transformer_csi_tuned.py tune` ranks configurations by validation mean error, with validation NLL as the tie-break, and evaluates only the selected configuration on the test split (`best_run_test/`). The submitted version evaluated every configuration on the test split and ranked by test error, which makes the selected result optimistic.

## 4. Run classical baselines

Lab:

```bat
python src\classical_csi_baselines_windowed.py --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\classical_lab_window10_all_argmax --window-size 10 --aggregation argmax
```

Meeting Room:

```bat
python src\classical_csi_baselines_windowed.py --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\classical_meeting_window10_all_weighted --window-size 10 --aggregation weighted
```

## 5. Run DeepFi-style model

Lab:

```bat
python src\deepfi_pipeline.py train --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\lab_models --epochs 40 --batch-size 64 --lr 0.001
python src\deepfi_pipeline.py evaluate --processed runs\lab_prepared\processed_dataset.npz --model-dir runs\lab_models --out-dir runs\lab_eval --window-size 10
```

Meeting Room:

```bat
python src\deepfi_pipeline.py train --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\meeting_models --epochs 40 --batch-size 64 --lr 0.001
python src\deepfi_pipeline.py evaluate --processed runs\meeting_prepared\processed_dataset.npz --model-dir runs\meeting_models --out-dir runs\meeting_eval --window-size 10
```

## 6. Run CNN

Lab:

```bat
python src\cnn_csi_windowed.py train --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\cnn_lab --window-size 10 --channels 32 --dropout 0.2 --epochs 30 --batch-size 64 --lr 0.001
python src\cnn_csi_windowed.py evaluate --processed runs\lab_prepared\processed_dataset.npz --model runs\cnn_lab\models\best_cnn.pt --out-dir runs\cnn_lab_eval_argmax --aggregation argmax
```

Meeting Room:

```bat
python src\cnn_csi_windowed.py train --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\cnn_meeting --window-size 10 --channels 32 --dropout 0.2 --epochs 30 --batch-size 64 --lr 0.001
python src\cnn_csi_windowed.py evaluate --processed runs\meeting_prepared\processed_dataset.npz --model runs\cnn_meeting\models\best_cnn.pt --out-dir runs\cnn_meeting_eval_argmax --aggregation argmax
```

## 7. Run TCN

Lab:

```bat
python src\tcn_csi_windowed.py train --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\tcn_lab --window-size 10 --proj-dim 64 --channels 64 --levels 4 --kernel-size 3 --dropout 0.2 --epochs 30 --batch-size 64 --lr 0.001
python src\tcn_csi_windowed.py evaluate --processed runs\lab_prepared\processed_dataset.npz --model runs\tcn_lab\models\best_tcn.pt --out-dir runs\tcn_lab_eval_argmax --aggregation argmax
```

Meeting Room:

```bat
python src\tcn_csi_windowed.py train --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\tcn_meeting --window-size 10 --proj-dim 64 --channels 64 --levels 4 --kernel-size 3 --dropout 0.2 --epochs 30 --batch-size 64 --lr 0.001
python src\tcn_csi_windowed.py evaluate --processed runs\meeting_prepared\processed_dataset.npz --model runs\tcn_meeting\models\best_tcn.pt --out-dir runs\tcn_meeting_eval_argmax --aggregation argmax
```

## 8. Run tuned Transformer

The final configuration used in the report ("Focus C": `d_model` 128, 2 layers, feed-forward 384) is not one of the `tune` presets, so these commands train it directly. Add `--val-split random` to reproduce the submitted validation split.

Final Lab model:

```bat
python src\transformer_csi_tuned.py train --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\transformer_lab_focus_C --window-size 10 --d-model 128 --nhead 4 --num-layers 2 --dim-feedforward 384 --dropout 0.2 --input-dropout 0.05 --label-smoothing 0.02 --weight-decay 0.0001 --epochs 80 --batch-size 128 --lr 0.0005 --patience 15
python src\transformer_csi_tuned.py evaluate --processed runs\lab_prepared\processed_dataset.npz --model runs\transformer_lab_focus_C\models\best_transformer.pt --out-dir runs\transformer_lab_focus_C_eval_argmax --aggregation argmax
```

Final Meeting Room model:

```bat
python src\transformer_csi_tuned.py train --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\transformer_meeting_focus_C --window-size 10 --d-model 128 --nhead 4 --num-layers 2 --dim-feedforward 384 --dropout 0.2 --input-dropout 0.05 --label-smoothing 0.02 --weight-decay 0.0001 --epochs 80 --batch-size 128 --lr 0.0005 --patience 15
python src\transformer_csi_tuned.py evaluate --processed runs\meeting_prepared\processed_dataset.npz --model runs\transformer_meeting_focus_C\models\best_transformer.pt --out-dir runs\transformer_meeting_focus_C_eval_argmax --aggregation argmax
```

Optional tuning search:

```bat
python src\transformer_csi_tuned.py tune --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\tune_transformer_lab_overnight --preset overnight --window-size 10 --epochs 80 --batch-size 128 --patience 15
python src\transformer_csi_tuned.py tune --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\tune_transformer_meeting_overnight --preset overnight --window-size 10 --epochs 80 --batch-size 128 --patience 15
```

## 9. Prepare Figshare robustness datasets

The 10 recordings cover 5 distances (1–5 m) in 2 directions. The angle in each file name is the transmitter's direction from the receiver, measured from the broadside of its antenna array, not the way the transmitter faces. The submitted report called this "orientation".

`--features` chooses the values stored for each packet. The default is `amplitude`, as in the report. Several can be combined, for example `--features amplitude antenna-phase`:

| Kind | Values | What it holds |
| --- | --- | --- |
| `amplitude` | 90 | amplitude per antenna and subcarrier |
| `antenna-phase` | 120 | cosine and sine of the phase difference between neighbouring antennas |
| `subcarrier-phase` | 174 | cosine and sine of the phase difference between neighbouring subcarriers |

Antenna phase differences depend on the transmitter's direction. They may help the mixed-coordinate benchmark, where direction is part of the answer, but can hurt transfer to an unseen direction. Compare with amplitude alone before drawing conclusions. The DeepFi-style `train` and `evaluate` commands expect the 90 amplitudes only.

Mixed direction benchmark:

```bat
python src\figshare_intel5300_prepare.py --data-dir figshare_intel5300\wifi_csi_data_loc --out-dir runs\fig_mixed_coordinate_50k --mode mixed-coordinate --max-packets-per-condition 50000
```

Direction transfer, 30 degrees to minus 60 degrees:

```bat
python src\figshare_intel5300_prepare.py --data-dir figshare_intel5300\wifi_csi_data_loc --out-dir runs\fig_train30_testminus60_50k --mode train30-testminus60 --max-packets-per-condition 50000
```

Direction transfer, minus 60 degrees to 30 degrees:

```bat
python src\figshare_intel5300_prepare.py --data-dir figshare_intel5300\wifi_csi_data_loc --out-dir runs\fig_trainminus60_test30_50k --mode trainminus60-test30 --max-packets-per-condition 50000
```

## 10. Run Figshare experiments

Classical baselines:

```bat
python src\classical_csi_baselines_windowed.py --processed runs\fig_mixed_coordinate_50k\processed_dataset.npz --out-dir runs\classical_fig_mixed_coordinate_50k_argmax --window-size 10 --aggregation argmax
python src\classical_csi_baselines_windowed.py --processed runs\fig_train30_testminus60_50k\processed_dataset.npz --out-dir runs\classical_fig_train30_testminus60_50k_argmax --window-size 10 --aggregation argmax
python src\classical_csi_baselines_windowed.py --processed runs\fig_trainminus60_test30_50k\processed_dataset.npz --out-dir runs\classical_fig_trainminus60_test30_50k_argmax --window-size 10 --aggregation argmax
```

Transformer:

```bat
python src\transformer_csi_tuned.py train --processed runs\fig_mixed_coordinate_50k\processed_dataset.npz --out-dir runs\transformer_fig_mixed_coordinate_50k --window-size 10 --d-model 128 --nhead 4 --num-layers 2 --dim-feedforward 384 --dropout 0.2 --input-dropout 0.05 --label-smoothing 0.02 --weight-decay 0.0001 --epochs 40 --batch-size 256 --lr 0.0005 --patience 8
python src\transformer_csi_tuned.py evaluate --processed runs\fig_mixed_coordinate_50k\processed_dataset.npz --model runs\transformer_fig_mixed_coordinate_50k\models\best_transformer.pt --out-dir runs\transformer_fig_mixed_coordinate_50k_eval_argmax --aggregation argmax

python src\transformer_csi_tuned.py train --processed runs\fig_train30_testminus60_50k\processed_dataset.npz --out-dir runs\transformer_fig_train30_testminus60_50k --window-size 10 --d-model 128 --nhead 4 --num-layers 2 --dim-feedforward 384 --dropout 0.2 --input-dropout 0.05 --label-smoothing 0.02 --weight-decay 0.0001 --epochs 40 --batch-size 256 --lr 0.0005 --patience 8
python src\transformer_csi_tuned.py evaluate --processed runs\fig_train30_testminus60_50k\processed_dataset.npz --model runs\transformer_fig_train30_testminus60_50k\models\best_transformer.pt --out-dir runs\transformer_fig_train30_testminus60_50k_eval_argmax --aggregation argmax

python src\transformer_csi_tuned.py train --processed runs\fig_trainminus60_test30_50k\processed_dataset.npz --out-dir runs\transformer_fig_trainminus60_test30_50k --window-size 10 --d-model 128 --nhead 4 --num-layers 2 --dim-feedforward 384 --dropout 0.2 --input-dropout 0.05 --label-smoothing 0.02 --weight-decay 0.0001 --epochs 40 --batch-size 256 --lr 0.0005 --patience 8
python src\transformer_csi_tuned.py evaluate --processed runs\fig_trainminus60_test30_50k\processed_dataset.npz --model runs\transformer_fig_trainminus60_test30_50k\models\best_transformer.pt --out-dir runs\transformer_fig_trainminus60_test30_50k_eval_argmax --aggregation argmax
```

## 11. Run the tests

```bat
python -m pip install pytest
python -m pytest tests
```

The tests use small synthetic datasets and finish in a few minutes on CPU.

## 12. Check results

Print all metric files:

```bat
dir runs\metrics.json /s /b
dir runs\metrics_per_model.json /s /b
dir runs\metrics_summary.json /s /b
```

Save all metrics into one text file:

```bat
python -c "from pathlib import Path; paths=sorted(list(Path('runs').rglob('metrics.json'))+list(Path('runs').rglob('metrics_per_model.json'))+list(Path('runs').rglob('metrics_summary.json'))); Path('ALL_REPORT_METRICS_DUMP.txt').write_text(''.join('\n\n===== '+str(p)+' =====\n'+p.read_text(errors='ignore') for p in paths), encoding='utf-8'); print('saved', len(paths), 'metric files')"
notepad ALL_REPORT_METRICS_DUMP.txt
```

## 13. Expected outputs

Each experiment writes outputs into `runs\...`, including:

```text
metrics.json
metrics_per_model.json
metrics_summary.json
predictions.csv
predictions_<model>.csv
models\best_*.pt
train_history.json
tune_results_ranked.csv
```

## 14. Direction-adaptation experiment

`src/direction_adaptation.py` asks how much of the gap between directions can be closed with a little data from the target direction. It reads a cross-direction file from section 9 (`train30-testminus60` or `trainminus60-test30`): the training split is the source direction and the test split is the target.

Each target recording is cut in time. The first `--adapt-fraction` (default 0.5) is the adaptation pool; the rest is the evaluation part. Every method is scored on the same evaluation part, which no method trains on. The methods are described in [MODELS.md](MODELS.md#direction-adaptation-direction_adaptationpy):

- `source_only`: no adaptation.
- `standardise`, `coral`, `adabn`, `dann`: use the pool without labels.
- `fewshot_k<k>`: fine-tune the source model on the first k labelled windows of each target recording (`--shots`).
- `oracle`: train on the whole labelled pool. An upper reference, not an adaptation method.
- `--with-knn` adds k-NN versions of source-only, standardise, CORAL and oracle.

Checkpoints are chosen on source validation data only (for the oracle, on its own pool), so no method sees target labels beyond what its row says. Each neural method runs once per seed (`--seeds`, default 0 1 2).

```bat
python src\direction_adaptation.py --processed runs\fig_train30_testminus60_50k\processed_dataset.npz --out-dir runs\adapt_tcn_train30_testminus60 --model tcn --with-knn
python src\direction_adaptation.py --processed runs\fig_trainminus60_test30_50k\processed_dataset.npz --out-dir runs\adapt_tcn_trainminus60_test30 --model tcn --with-knn
```

Use `--model cnn` or `--model transformer` for the other networks; AdaBN is skipped for the Transformer, which has no BatchNorm. To test phase features, prepare the data with `--features` into a new folder and run the same command on it. Outputs:

```text
results.csv     one row per method and seed
summary.csv     mean and standard deviation across seeds
summary.md      the same as a table, with the chance level
config.json     settings, packet counts and chance level
```

Reading the results:

- The labels are the 5 transmitter distances, so chance accuracy is 20 %. `summary.md` also gives the mean error of a uniform guess (1.6 m) and of always answering 3 m (1.2 m). A method that does not beat 1.2 m has not shown useful distance estimation.
- The pool and the evaluation part come from the same recording, so the evaluation part is close in time to the adaptation data. Adapting once and then testing on a later session is a harder test, and these datasets cannot show it.
- There is one fixed pair of directions. A result here does not show robustness to other directions, devices or rooms, or to a transmitter that is turned on the spot.

## 15. Transmitter-angle estimation

This method did not work on the Figshare recordings: it assumes a constant phase offset per antenna, and the offsets appear to jump by 180° between recordings. See [RESULTS.md](RESULTS.md#transmitter-angle).

`src/angle_estimation.py` estimates the transmitter's direction from the phase differences between the receiver's three antennas. No location model is trained. It measures the constant phase each antenna adds using the first half of the recordings at one direction, then estimates the angle of the recordings at the other. It runs both ways round and uses the raw `.mat` files, not a prepared file.

```bat
python src\angle_estimation.py --data-dir figshare_intel5300\wifi_csi_data_loc --out-dir runs\angle_estimation
```

`summary.md` lists the errors next to two answers that need no CSI: always the calibration angle (90° error) and always broadside (0°).

Reading the results:

- The dataset does not say in which order the antennas are numbered along the array, and one calibration direction cannot reveal it. Both orders are reported. Do not pick the one with the lower target error, because that uses the target labels.
- `config.json` gives the antenna offsets for each calibration recording. If they differ widely between distances, the offsets are not constant or reflections are strong, and the calibration cannot be trusted.
- The output is an angle, not a position. A position also needs a distance, which this method does not give.

## 16. Matched benchmark (Qiang Lab and Meeting Room)

`src/matched_benchmark.py` compares k-NN, SVM, Random Forest, CNN, TCN and the final Transformer on one prepared dataset, with the same test windows and scoring. Neural models use block validation and the settings in sections 6 to 8. No setting is chosen on the test split. Prepare the data again first (section 3) if it was made by the submitted version.

```bat
python src\matched_benchmark.py --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\benchmark_meeting --order-test
python src\matched_benchmark.py --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\benchmark_lab --order-test
```

- Neural models and the Random Forest run with five seeds (`--seeds`). k-NN and the SVM have no randomness and run once.
- All models score every test packet or window, and each window gives one reference point (highest score).
- The SVM and the Random Forest train on at most 200 packets per reference point, spread evenly over the training packets. Raise `--svm-max-per-class` and `--rf-max-per-class` to use more, at a large cost in time. k-NN uses all training packets, and the neural models use 90 % of the training windows, with the rest for validation. State this when comparing them. The validation packets are the last of each recording and closest in time to the test packets, so training on them could favour the classical models. `--no-val-classical` adds a second version of each classical model trained without them (`knn_no_val` and so on). It can be added to a finished benchmark: use the same command and folder, and only the new models run.
- In each window, k-NN and the Random Forest average packet probabilities. The SVM takes one vote per packet.
- `--order-test` asks whether the neural models use packet order. `shuffled_test` gives the normal model windows with their packets shuffled. `shuffled_both` trains and tests on shuffled windows. If `shuffled_both` matches the normal model, packet order adds nothing useful on this dataset.
- Finished runs are kept in `predictions/`. If the script is interrupted, run the same command again to continue.

Outputs: `summary.md` (tables), `summary.csv`, `comparisons.csv` (differences from the Transformer, and from the unshuffled model), `runs.csv` (one row per seed) and `config.json` (settings, dataset size and guessing references).

The 95 % intervals resample reference points, because windows from one point are nearly copies of each other. They describe this session only: the training and test packets come from the same recordings. `error when wrong` and `wrong answers at the nearest point` help explain why the two rooms differ. Results: [RESULTS.md](RESULTS.md#qiang-lab-and-meeting-room-matched-benchmark).

## 17. Held-out reference points (Qiang Lab and Meeting Room)

The benchmark in section 16 tests on later packets from recordings the models were trained on. `src/held_out_points.py` leaves whole reference points out of training and asks the models to place them. It needs no new data.

```bat
python src\held_out_points.py --processed runs\meeting_prepared\processed_dataset.npz --out-dir runs\held_out_meeting
python src\held_out_points.py --processed runs\lab_prepared\processed_dataset.npz --out-dir runs\held_out_lab
```

- The points are split at random into five folds. Each point is held out once, and most of its neighbours stay in training, which is the easy case.
- In each fold, 10 % of the remaining points choose the epoch of the neural models and the k of k-NN. No model trains on them. The held-out points are used only for the final score.
- `cnn_class`, `tcn_class` and `transformer_class` are the classifiers of section 16. They answer with the average of the training points, weighted by probability. `_coord` versions predict coordinates directly.
- `_last_epoch` rows show the fully trained model. The chosen epoch can be an early one, before the model has learnt even its training points, so read both.
- k-NN compares each window with the average signal of each point. The Random Forest predicts coordinates and uses at most 200 packets per point.
- The amplitude scaling from `prepare` used the training packets of all points, including held-out ones. It is one shift and scale per feature.

How to read `summary.md`:

- `constant` is the best single answer for the training points. A model shows knowledge of position only if its difference from `constant` is below zero with an interval that excludes zero.
- `nearest_training_point` is the best that an answer limited to training points could do.
- `Error at known points` should be low for a trained model. If it is high, the model was not trained enough for its held-out error to mean much.
- The signal map uses no model. It shows whether points close together on the map have more similar signals than points far apart.

A good result would not rule out effects of recording order: neighbouring points may have been recorded one after another. A poor result would not say why: the signal may change too quickly over the grid spacing, or each recording may carry its own marks. Results: [RESULTS.md](RESULTS.md#locating-points-left-out-of-training).
