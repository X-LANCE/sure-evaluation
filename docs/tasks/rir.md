# RIR Estimation and Spatial Audio

The RIR estimation task evaluates predicted room impulse responses against reference RIRs.
Rows use `prediction_rir` and `reference_rir` paths and align by `sample_id`.
The audio files may be WAV/FLAC or NumPy `.npy`/`.npz` arrays. NumPy arrays
must provide `sample_rate` in the row because they do not carry an embedded
rate. The files must have matching sample rates and channel counts; spatial
metrics require at least two channels. Each pair is truncated to the shorter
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
| `rir_edt_m_mae` | 500 Hz/1 kHz octave-band EDT MAE in seconds | lower is better |
| `rir_edt_broadband_mae` | broadband EDT MAE in seconds | lower is better |
| `rir_edt_jnd_mae` | EDT error divided by 5% reference EDT (`x_jnd`) | lower is better |
| `rir_c80_jnd_mae` | C80 error divided by 1 dB (`x_jnd`) | lower is better |
| `rir_d50_jnd_mae` | D50 error divided by 0.05 (`x_jnd`) | lower is better |
| `rir_ts_jnd_mae` | centre-time error divided by 10 ms (`x_jnd`) | lower is better |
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

## Optional early decay and JND metrics

The six new routes accept one or more channels. Select them by metric name or
exact ID. The default seven metrics and all existing scores are unchanged.
Saved configurations including `rir.any.rir_iacc_mae.rir_iacc_mae_v1` still
run with the original implementation. Historical main-branch scores need
no migration. To add new columns, score the same paired RIR files and join
the results by `sample_id`.

```text
rir.any.rir_edt_m_mae.rir_edt_m_mae_v1
rir.any.rir_edt_broadband_mae.rir_edt_broadband_mae_v1
rir.any.rir_edt_jnd_mae.rir_edt_jnd_mae_v1
rir.any.rir_c80_jnd_mae.rir_c80_jnd_mae_v1
rir.any.rir_d50_jnd_mae.rir_d50_jnd_mae_v1
rir.any.rir_ts_jnd_mae.rir_ts_jnd_mae_v1
```

For each RIR, the first broadband sample within 20 dB of its peak sets a
shared onset across channels. For each channel, the octave routes measure the
parameter in two bands (500 Hz and 1 kHz) and average the values before
comparing prediction and reference. They use a sixth-order Butterworth
prototype and forward-backward filtering. Install `sure-evaluation[audio]`
for SciPy and SoundFile. The upper band edge must be below Nyquist.

EDT is −60 divided by the slope in dB/s fitted from onset through the first
−10 dB crossing of the normalized Schroeder energy decay curve. Both EDT MAEs
average absolute errors in seconds. The broadband route skips filtering.
A fit requires at least five points including the crossing. The existing
EDC error measures a curve difference in dB.

| Parameter | Measurement from onset | One JND |
| --- | --- | --- |
| EDT | Octave-band EDT in seconds | 5% of the channel's reference EDT |
| C80 | 10 log10 of energy before 80 ms divided by energy from 80 ms onward | 1 dB |
| D50 | Energy before 50 ms divided by total energy | 0.05 |
| Ts | Energy-weighted mean time in ms | 10 ms |

Thresholds follow ISO 3382-1:2009, informative Annex A, Table A.1.
The channel and pass-rate rules below are benchmark conventions. This
comparison does not establish compliance with auditorium measurement,
noise compensation or IEC 61260 filter requirements.

Each channel's absolute error is divided by its own threshold. Scores
average channels within each sample and then weight samples equally.
Lower is better. Each result includes `absolute_mae`, `absolute_unit`,
`mean_jnd`, `passed_samples`, `valid_samples`, `total_samples` and
`within_one_jnd_percent`. The percentage is 100 times the fraction of
samples where **all channels** meet that parameter's threshold. Higher
is better. Undefined values fail the selected route, so every successful
run includes all requested samples. For RIRs shorter than 80 ms, omit C80.

Select the four JND metrics together with

```bash
sure-eval metric describe rir --metrics rir_edt_jnd_mae,rir_c80_jnd_mae,rir_d50_jnd_mae,rir_ts_jnd_mae --output jnd.json
```

The bundle reports the first metric (EDT JND) at the top level. Read
`details.results` for each parameter and its independent pass rate.

```text
rir.any.multi.rir_edt_jnd_mae.rir_edt_jnd_mae_v1__rir_c80_jnd_mae.rir_c80_jnd_mae_v1__rir_d50_jnd_mae.rir_d50_jnd_mae_v1__rir_ts_jnd_mae.rir_ts_jnd_mae_v1
```

## Existing RIR bundles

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

## CLI

```bash
sure-eval metric routes rir --metric npm --json
sure-eval metric routes rir --metric iacc --json
sure-eval metric describe rir --metric npm --output rir_pipeline.json --json
sure-eval metric run --pipeline rir_pipeline.json --samples-jsonl rir_samples.jsonl --output-dir /tmp/rir_eval --json
```
