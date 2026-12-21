# RIR Estimation and Spatial Audio

The RIR estimation task evaluates predicted room impulse responses against reference RIRs.
Rows use `prediction_rir` and `reference_rir` paths and align by `sample_id`.
The audio files may be WAV/FLAC or NumPy `.npy`/`.npz` arrays. NumPy arrays
must provide `sample_rate` in the row because they do not carry an embedded
rate. The files must have matching sample rates and channel counts; spatial
metrics require at least two channels. By default each pair is truncated to the shorter
file before scoring. NPM searches one common lag within +/-256 samples;
acoustic metrics begin each channel near its own strongest impulse; spatial
metrics use the channel signals as provided. Rows must refer to the same
source, room, microphone positions, and channel order. Each metric averages
its per-sample scores with equal weight. Every `per_sample` entry records
reference-side and prediction-side values with the unit. Multi-channel
spatial entries include each channel-0-relative pair; ILD/IPD additionally
report the valid frequency-bin count and absolute-error sum used for the mean.

An undefined RT30, RT60, DRR, clarity, or reference EDC estimate fails the
evaluation with the sample and channel identified; channels are never silently
dropped from the score. IACC and ITD also reject undefined correlation (silent
or constant channels, or an empty selected window). A silent prediction can
still receive an EDC MAE against a valid reference; its optional correlation
diagnostic can be undefined. Reports retain input paths, effective sample
rate, channel layout/count, geometry metadata, original lengths, and the
paired length in `details.rows`.

The truncation policy measures only the shared duration; it does not penalize
a missing tail. ITD and DOA retain the fixed +/-1 ms search window, including
for microphone arrays. Array delays outside that window are not supported by
this protocol and the reported angle is not a general array-localization
estimate. Choose recordings compatible with these limits before comparing
scores. NPM's separate +/-256-sample alignment is unchanged.

The evaluator has two channel branches. The single-channel branch accepts one
channel and computes the base NPM, RT30, RT60, DRR, C50, C80, and EDC metrics. The
multi-channel branch computes the same base metrics before adding spatial
metrics. IACC is restricted to an exact binaural pair. ITD, ILD, IPD, and DOA
accept two or more channels and report one pair for every `chN` relative to
`ch0`; the metric score is the mean over those pairs. Set `channel_layout` to
`mono`, `multi_channel`, or `binaural_lr` when the layout is known; `auto` is
used when it is omitted.

## Metrics

| Metric | Meaning | Direction |
|---|---|---|
| `rir_npm` | normalized projection misalignment in dB | lower is better |
| `rt30_mae` | measured 30 dB decay-time error in seconds | lower is better |
| `rt60_mae` | absolute RT60 error in seconds | lower is better |
| `rir_drr_mae` | direct-to-reverberant ratio error in dB | lower is better |
| `rir_c50_mae` | C50 error in dB | lower is better |
| `rir_c80_mae` | C80 error in dB | lower is better |
| `rir_edc_mae` | energy decay curve MAE above -40 dB in dB | lower is better |
| `rir_iacc_mae` | compatibility alias for full-window IACC error | lower is better |
| `rir_iacc_full_mae` | full-window interaural cross-correlation coefficient error in a +/-1 ms window | lower is better |
| `rir_iacc_early_mae` | IACC from the ch0 direct peak through 80 ms | lower is better |
| `rir_iacc_late_mae` | IACC after the ch0 direct peak plus 80 ms | lower is better |
| `rir_itd_mae` | interaural time difference error in ms in a +/-1 ms window | lower is better |
| `rir_ild_mae` | ch0-relative interchannel level error in dB | lower is better |
| `rir_ipd_mae` | ch0-relative interchannel phase error in radians | lower is better |
| `rir_doa_mae` | ch0-relative TDOA-derived DOA error in degrees | lower is better |

The default bundle is:

```text
rir.any.multi.rir_npm.rir_npm_v1__rt30_mae.rt30_mae_v1__rt60_mae.rt60_mae_v1__rir_drr_mae.rir_drr_mae_v1__rir_c50_mae.rir_c50_mae_v1__rir_c80_mae.rir_c80_mae_v1__rir_edc_mae.rir_edc_mae_v1
```

The bundle's top-level `score` is `rir_npm`; all metric scores are in
`details.results`. This is a reporting convention, not a combined score.

For cross-channel base evaluation, the curated bundle is:

```text
rir.any.multi.rir_npm.rir_npm_v1__rt30_mae.rt30_mae_v1__rt60_mae.rt60_mae_v1__rir_drr_mae.rir_drr_mae_v1__rir_c50_mae.rir_c50_mae_v1__rir_c80_mae.rir_c80_mae_v1__rir_edc_mae.rir_edc_mae_v1
```

It accepts the monaural and multi-channel branches because it contains only
the shared base metrics. The existing atomic routes remain available for
single-metric evaluation. Add the spatial bundle separately when the samples
meet the IACC two-channel contract.

For multi-channel spatial evaluation with more than two channels, use the
registered spatial bundle without IACC:

```text
rir.any.multi.rir_npm.rir_npm_v1__rt30_mae.rt30_mae_v1__rt60_mae.rt60_mae_v1__rir_drr_mae.rir_drr_mae_v1__rir_c50_mae.rir_c50_mae_v1__rir_c80_mae.rir_c80_mae_v1__rir_edc_mae.rir_edc_mae_v1__rir_itd_mae.rir_itd_mae_v1__rir_ild_mae.rir_ild_mae_v1__rir_ipd_mae.rir_ipd_mae_v1__rir_doa_mae.rir_doa_mae_v1
```

This bundle reports the remaining spatial metrics as channel-0-relative pairs;
IACC is intentionally absent because it is defined only for an exact binaural
pair.

For the binaural spatial chain, start with the same NPM, RT30, RT60, DRR,
C50, C80, and EDC base metrics, then select the registered bundle containing
`rir_iacc_full_mae`, `rir_iacc_early_mae`, `rir_iacc_late_mae`, `rir_itd_mae`,
`rir_ild_mae`, `rir_ipd_mae`, and `rir_doa_mae`. Its pipeline ID is:

```text
rir.any.multi.rir_npm.rir_npm_v1__rt30_mae.rt30_mae_v1__rt60_mae.rt60_mae_v1__rir_drr_mae.rir_drr_mae_v1__rir_c50_mae.rir_c50_mae_v1__rir_c80_mae.rir_c80_mae_v1__rir_edc_mae.rir_edc_mae_v1__rir_iacc_full_mae.rir_iacc_full_mae_v1__rir_iacc_early_mae.rir_iacc_early_mae_v1__rir_iacc_late_mae.rir_iacc_late_mae_v1__rir_itd_mae.rir_itd_mae_v1__rir_ild_mae.rir_ild_mae_v1__rir_ipd_mae.rir_ipd_mae_v1__rir_doa_mae.rir_doa_mae_v1
```

Its top-level score is `rir_npm`; spatial scores remain separate entries in
`details.results`.

Example row:

```json
{"sample_id":"room001_utt001","prediction_rir":"pred.wav","reference_rir":"ref.wav","sample_rate":16000,"channel_layout":"mono"}
```

All three IACC window metrics require exactly two channels. The other spatial metrics use
channel 0 as the reference channel and report `pair_count` plus per-channel
pair details. ITD uses a normalized cross-correlation search over +/-1 ms.
`rir_doa_mae` additionally requires `metadata.microphone_spacing_m`; for
channel `N` the default spacing is `N * microphone_spacing_m`, or an explicit
`channel_spacings_m` list can be supplied. Its optional `sound_speed_mps`
defaults to 343 m/s.

The scoring nodes run in-process with the package's `audio` extra. They do
not need model checkpoints or node-local environments. A model may generate
the predicted RIR in a separate environment such as `usddps-recrir`; scoring
only consumes the resulting audio files.

## Versioned scoring

**Use v1 to reproduce prior evaluations.** Loading an existing pipeline
JSON, describing a metric by its canonical name, or requesting the default
bundle continues to select v1. No conversion is required. The exact legacy
identifier `rir.any.rir_iacc_mae.rir_iacc_mae_v1` and its `iacc` and
`rir_iacc` selectors still produce the `rir_iacc_mae` report key. For the
revised full-window scorer select `rir.any.rir_iacc_full_mae.rir_iacc_full_mae_v2`
and read `rir_iacc_full_mae`. ILD and IPD stay on v1.

**To migrate**, describe a fresh pipeline by the desired ID and rerun the same
paired RIRs into a new directory. Keep the original JSON and reports. Store
the pipeline ID and node versions with comparisons. For a ranking, rescore
every model in each affected column. No formula converts old scores into v2
scores. In particular, unpublished draft results from commit `7dd2b8a` used
revised formulas with v1 labels. Recompute those columns from the audio for
either target protocol.

```bash
sure-eval metric routes rir --metric rt30_mae --json
sure-eval metric describe rir --pipeline-id rir.any.rt30_mae.rt30_mae_v2 --output t30.json
sure-eval env setup --pipeline t30.json --dry-run --json
sure-eval env check --pipeline t30.json --json
sure-eval metric run --pipeline t30.json --samples-jsonl samples.jsonl --output-dir t30-results --validate-env --json
```

For a bundle, append `/v2` to each selected execution metric, for example
`--metrics rt30_mae/v2,rt60_mae`. Each member retains its canonical report key,
node ID, version and member pipeline ID. Run two versions of the same metric in
separate reports to avoid duplicate result keys.

### Changes in v2

- NPM uses both entire input energies and zero extension for the shared
  ±256-sample lag search. A delayed prediction has a positive lag. The
  input row records the per-metric length policy. Other metrics still
  truncate the pair to its shorter duration.
- RT30 fits in-range Schroeder decay samples from −5 to −35 dB and returns
  −60/slope in seconds. The v1 score compares measured 30 dB durations.
  RT60 uses the same v2 fit, with a −5 to −25 dB fallback. Each fit needs
  the lower threshold to be reached and at least two distinct in-range levels.
  When both T30 fits succeed, the two v2 scores coincide.
- EDC normalizes energy with a denominator floor of 1e-12, then clamps the
  ratio to 1e-12. The reference mask remains ≥ −40 dB.
- DRR includes the 2.5 ms on both sides of the peak, including both endpoints.
  For C50/C80, the sample at the exact boundary now belongs to the late window.
- IACC, ITD and DOA center and normalize each lag on the overlapping samples
  within ±1 ms. Positive ITD means the other channel follows ch0. This reverses
  the signed v1 lag convention and can change the maximizing lag. The three IACC
  windows still require two channels. ITD and DOA still average ch0-relative
  pair errors, and DOA requires microphone spacing.

### Fixed input comparison

[Regression fixtures](../../tests/test_rir_versions.py) exercise short tails,
known decays, split points, low energy and correlation windows. Each row
compares the same synthetic input on upstream v1 and opt-in v2. These numbers
illustrate protocol changes only. The fixture names match the test cases.

| New pipeline ID | Fixture | Unit | v1 | v2 |
| --- | --- | --- | ---: | ---: |
| `rir.any.rir_npm.rir_npm_v2` | tail | dB | -200.00000000 | -6.98970004 |
| `rir.any.rt30_mae.rt30_mae_v2` | decay | s | 0.15000000 | 0.29999286 |
| `rir.any.rt60_mae.rt60_mae_v2` | decay | s | 0.29999277 | 0.29999286 |
| `rir.any.rir_drr_mae.rir_drr_mae_v2` | windows | dB | 6.72641066 | 5.80870692 |
| `rir.any.rir_c50_mae.rir_c50_mae_v2` | windows | dB | 3.00140959 | 6.72641066 |
| `rir.any.rir_c80_mae.rir_c80_mae_v2` | windows | dB | 1.18099312 | 3.00140959 |
| `rir.any.rir_edc_mae.rir_edc_mae_v2` | floor | dB | 1.24938737 | 0.00000000 |
| `rir.any.rir_iacc_full_mae.rir_iacc_full_mae_v2` | lag | coefficient | 0.87956177 | 0.85756796 |
| `rir.any.rir_iacc_early_mae.rir_iacc_early_mae_v2` | early | coefficient | 0.15873493 | 0.00000000 |
| `rir.any.rir_iacc_late_mae.rir_iacc_late_mae_v2` | late | coefficient | 0.87956177 | 0.85756796 |
| `rir.any.rir_itd_mae.rir_itd_mae_v2` | lag | ms | 0.00000000 | 1.00000000 |
| `rir.any.rir_doa_mae.rir_doa_mae_v2` | lag | degrees | 0.00000000 | 30.00000000 |

## CLI

```bash
sure-eval metric routes rir --metric rir_npm --json
sure-eval metric routes rir --metric rir_iacc_mae --json
sure-eval metric describe rir --metric npm --output rir_pipeline.json --json
sure-eval metric run --pipeline rir_pipeline.json --samples-jsonl rir_samples.jsonl --output-dir /tmp/rir_eval --json
```
