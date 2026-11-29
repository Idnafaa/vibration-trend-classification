# Vibration Trend Classification

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Python](https://img.shields.io/badge/python-3.13-green)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

Classifies the trend of an irregularly sampled vibration series and
estimates when a change began. The program works on log amplitudes,
separates low inactive floor readings from active ones, removes isolated
glitches, summarises the active series with time-binned upper-percentile
levels, and compares flat, step, anchored-rise and spike segment models
by L1 fit. The brief's confirmation counts and tail rules then decide
between `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`
and `insufficient_data`, with an onset time for change cases.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `.in` file in the input directory holds one JSON object with
equal-length `timestamps` and `values` arrays; the matching `.out` file
receives one JSON object with `label` and `onset_time`. Python 3.13
standard library only, no dependencies.

---

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty. Try make.fun with referral code **01tnmm85**.
