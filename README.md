# Vibration Trend Classifier

Glitch-aware change-point classifier for vibration trend series, built for
the make.fun bounty "Vibration Trend Classification and Onset Estimation".

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` per `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` per matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

How it works (all in log10 amplitude, where multiplicative changes are
additive):

- The low inactive floor is split off as the lowest dense value mode, well
  below the main level, with a valley between them — accepted only when its
  readings are interleaved with higher readings, sit in an interior
  inactive block, or leave under 14 days of higher readings (so a genuine
  low baseline before a step or rise is never eaten).
- Isolated sensor glitches are dropped (both neighbours must disagree with
  the reading); glitches still count for the insufficient-data rules.
- Rules A/B/C for `insufficient_data` are applied exactly as briefed
  (fewer than 15 active readings; active span under 14 days; a clear
  departure in only the last 2–5 readings with the under-7-day midpoint
  test), before any shape test.
- Change points are found with a two-segment fit on a time-binned clean
  series; the onset is refined by a novelty-guarded sequential search
  (a switch between recurring operating levels is not an onset) and, for
  slow rises, by back-extrapolating the early post-onset line to the
  pre-change level.
- The post-onset shape decides the label: a peak that mostly recovers is
  a spike (it must rise to its peak, so a decaying restart transient does
  not count); a late post still rising above its middle third is a
  sustained rise; otherwise a persistent plateau is a step. Confirmed
  changes must meet the brief's minimums (≥6 readings strictly before
  onset spanning ≥10 days, ≥7 at/after onset spanning ≥14 days).

Local QA: 8/8 public examples pass with the kit's house checker, 20/20
synthetic edge cases (rules A/B/C variants, step across a gap, full and
partial spike recovery, restart transient, lone glitch, negligible drift,
two-stage rise, 10x step, recurring levels) and 11/11 extra adversarial
cases (sparse sampling, weekly cycles, heavy-tailed noise, minimum
confirmation). A synthetic 30,000-point series runs in ~0.26 s, well
under the 1.2 s cap. Output is deterministic: two runs write identical
bytes.
