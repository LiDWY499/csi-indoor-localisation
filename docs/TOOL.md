# indoorpos

Position a phone inside a building from the signals it already receives: Wi-Fi, Bluetooth beacons, its motion sensors and the magnetic field. No special hardware is needed, but the building has to be surveyed first.

The tool also answers the question that matters before anyone builds an app: **how accurate would it be in this building?** It holds out whole walks, positions them, and compares the result with where the surveyor really was.

## Try it

Python 3.10 or later. No download of data and no graphics card are needed.

```sh
git clone https://github.com/LiDWY499/csi-indoor-localisation
cd csi-indoor-localisation
python -m pip install .
indoorpos try
```

This takes about a minute. It simulates a building with two floors, tests the method on it, learns the building, and follows a new recording. The files are in `indoorpos_try`, and `indoorpos_try/building` shows the layout to use for your own recordings. The signals are simulated, so the accuracy it prints says nothing about real buildings. For those, see [the results in 36 malls](MALL.md#36-malls-mloc).

The modules are installed under plain names such as `mall_data`, so use a virtual environment.

## Your own building

1. **Survey.** Walk every corridor with a phone held flat, in both directions, recording Wi-Fi scans, Bluetooth beacons and motion sensors. At known places, such as corners and shop fronts, mark your true position. Record at least 20 walks, and 5 on each floor.
2. **Survey again** at least a week later, with a few walks. Signals change, and only a later visit shows by how much.
3. **Check** the files: `indoorpos check --data my_building`
4. **Test**: `indoorpos test --data my_building --out results`. The answer is in `results/report.md`.
5. **Learn** from all walks: `indoorpos fit --data my_building --model my_building.model`
6. **Follow** a new recording: `indoorpos locate --model my_building.model --walk new_recording --out track.csv`

`track.csv` holds the time, floor, x and y once a second. Every position uses only what the phone had received by then, so it is what an app could have shown. Step detection waits up to a second to be sure of a step.

Two limits to know before you start. Android lets an app start only [four Wi-Fi scans every two minutes](https://developer.android.com/develop/connectivity/wifi/wifi-scan), so beacons matter; the test includes this case. iPhones [do not let ordinary apps scan for Wi-Fi](https://developer.apple.com/documentation/technotes/tn3111-ios-wifi-api-overview).

## Files

```text
my_building/
  F1/                      one folder for each floor
    plan.json              optional
    walk01/                one folder for each recording
      waypoints.csv        true positions (not needed for locate)
      signals.csv          Wi-Fi and beacons
      motion.csv           optional, but steps and the magnetic field come from it
      info.json            optional
```

All files of one recording use the same clock, in seconds. It may start anywhere.

| File | Columns | Notes |
| --- | --- | --- |
| `waypoints.csv` | `time`, `x`, `y` | Metres. The plan may be turned to any angle; the tool works out which way is north. Between waypoints a steady walk in a straight line is assumed, so mark every corner. |
| `signals.csv` | `time`, `kind`, `id`, `rssi`, `age` (optional) | `kind` is `wifi` or `beacon`. `id` is the access point's BSSID, or anything that names one beacon. `rssi` is in dBm. Wi-Fi rows with the same time are one scan. `age` is how many seconds old a reading was; Android repeats old ones, and those over 10 s are dropped. |
| `motion.csv` | `time`, `ax`, `ay`, `az`, `qx`, `qy`, `qz`, `qw` (optional), `mx`, `my`, `mz` (optional) | 20 readings a second or more. Acceleration in m/s² with gravity included; the rotation vector as a quaternion; the magnetic field in microtesla. Axes as in [Android](https://developer.android.com/develop/sensors-and-location/sensors/sensors_overview#sensors-coords). |
| `info.json` | `phone`, `start` | For example `{"phone": "Pixel 8", "start": "2026-05-04T10:00:00"}`. Dates are needed to test a later visit, and phone names to test another phone. |
| `plan.json` | `outline`, `holes`, `rooms` | Corners in metres: `{"outline": [[0,0],[60,0],[60,40],[0,40]], "holes": [], "rooms": [{"name": "Books", "shape": [[0,0],[12,0],[12,6],[0,6]]}]}`. People are assumed to stay out of rooms and holes. |

Recordings in the format of [Indoor Location Competition 2.0](https://github.com/location-competition/indoor-location-competition-20) and MLoc work as they are. If a folder holds several buildings, choose one with `--building`.

## How it works

1. **Signals.** The new scan is compared with every scan from the survey, and the most similar ones vote on the floor and position (weighted k-nearest neighbours). `test --transformer` also trains a small Transformer and averages the two. In [36 malls](MALL.md#36-malls-mloc) that lowered the mean error by 0.6 m, at a much higher cost.
2. **Steps and walls.** A particle filter moves 500 guesses with every step and keeps those that fit the signals and the floor plan. Step length and the direction of the plan are learnt from the survey.
3. **Magnetic field.** Steel in the building bends the earth's field, and the pattern stays. The filter compares the field at every step with a map made from the survey, and learns how far the phone's own compass is off.

The settings are chosen on walks that are used neither for learning nor for testing. `src/indoorpos.py` is the command, `src/mall_positioning.py` the method, and [MALL.md](MALL.md) the evidence.

## Limits

- It works only where someone has surveyed, and only until the signals change too much. In two of twelve malls, a visit at least a week later failed badly.
- The surveyors in the tests held the phone flat in front of them. A phone in a pocket or bag has not been tested.
- Few phone models have been tested.
- A model file can run code when it is opened. Open only files you trust.
- A floor change during a recording is not followed well: the floor is worked out from all scans so far.
- Recordings of signals can reveal where a person was, and surveys list the access points of a building. Ask the building's owner before you survey it, and do not publish recordings of other people.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest tests
```
