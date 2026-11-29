# vibration-trend-01 — Vibration Trend Classification and Onset Estimation

Pure-stdlib Python 3.13 program. It reads an irregularly sampled vibration
series (JSON lines: `timestamps`, `values`) and classifies the baseline trend,
estimating the onset of any lasting or temporary change.

## Approach

1. **Inactive floor readings** are excluded by repeatedly splitting the
   values at the largest log-gap and keeping the cluster that is active in
   time (a floor block at the start, the end, or interleaved).
2. **Isolated glitches** (a reading deviating >2x from both agreeing
   neighbours) are excluded from levels but kept as timestamps for the
   data-sufficiency rules.
3. The series is binned into robust median levels (3-bin running median),
   the baseline is the median of the first bins cross-checked against the
   densest log-level cluster of the first half, and the noise scale comes
   from consecutive log-differences.
4. Elevated bins are scanned in time order. A **spike** peaks and recovers
   toward baseline; a **sustained rise** keeps rising to the end; a **step**
   moves to a persistent higher plateau. Onset is the midpoint between the
   last pre-departure reading and the first elevated reading, where a
   candidate only counts if no reading dips back below the elevation
   threshold within the next 5 days (a slow pre-change creep followed by a
   dip to baseline is not the onset).
5. The three **insufficient_data** rules (fewer than 15 active readings,
   active span under 14 days, or a clear upward departure only at the very
   end with 2–5 elevated readings and under 7 days to the last reading)
   take precedence over any shape.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `/input/<id>.in` produces `/output/<id>.out` with
`{"label": ..., "onset_time": ...}` — `onset_time` is `null` unless the
label is a change. Labels: `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data`.
