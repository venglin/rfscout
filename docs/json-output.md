# JSON output

Every command accepts `--json` and prints exactly one JSON object to stdout. `schema` names its
layout, with a version suffix that changes only on incompatible changes. Units:
* frequencies in **Hz**;
* times in **seconds** unless the key ends in `_ms` / `_us`;
* levels in **dB**.

## `rfscout.scan/1` (`scan`)

```jsonc
{
  "schema": "rfscout.scan/1",
  "file": "rec.cs8", "fc_hz": 433920000.0, "fs_hz": 2000000.0, "format": "cs8",
  "duration_s": 4.0, "skip_s": 0.25, "rbw_hz": 1953.12, "frames": 1953,
  "clip_fraction": 0.0,                 // ADC full-scale share; > 0.001 adds an overload warning
  "noise_floor_db_median": 12.3,
  "warnings": [],
  "signals": [ SIGNAL, ... ],           // sorted by frequency
  "elapsed_s": 1.5
}
```

`SIGNAL`:

```jsonc
{
  "f_hz": 433320000.0,                  // centre of the detected interval
  "f_peak_hz": 433320312.5,             // strongest bin
  "f_center_hz": 433319980.1,           // refined centre from the channel analysis (if identified)
  "bw_hz": 11718.8,                     // detection width (half of the peak excess, in dB)
  "snr_db": 57.2,                       // peak excess over the floor (best of mean/median/max-hold)
  "snr_median_db": 55.0,                // excess of the median spectrum: the continuous part
  "duty": 1.0,                          // share of frames above floor + 10 dB
  "first_s": 0.25, "last_s": 3.99, "n_bursts": 1,
  "found_by": "mean+median+maxhold",
  "burst_times_s": [5.3, 62.2, 119.3],  // weak-burst search only: start of each burst
  "period_s": 57.0,                     // same: repetition period, null if not regular (needs >= 3 bursts)
  "flags": [],                          // dc_spike, band_edge, clock_harmonic:<f>, iq_image_of:<f>, comb:<spacing>, alias_of:<f> (survey)
  "bands": ["ISM/SRD 433 MHz", "70 cm amateur"],
  "channel_fs_hz": 35200.0,
  "classification": {
    "label": "dmr",                     // see the label list below
    "confidence": 0.97,
    "summary": "DMR (ETSI TS 102 361), 4FSK 4800 sym/s, 2-slot TDMA; base station / repeater",
    "evidence": ["bw99 6.13 kHz, duty 1.00, SNR 18 dB, envelope excess +0.07", "DMR BS data: 166 hits, spacing 30.0 ms"],
    "alternatives": []                  // present for physical-layer-only results
  },
  "protocols": [ {"protocol": "DMR", "detail": "DMR BS data", "hits": 166, "spacing_ms": 30.0} ],
  "protocol_search": { ... },           // raw search results incl. near misses (period_fit, preamble_sync, ...)
  "features": { ... }                   // see below
}
```

Signals that were not analysed get `classification.label` set to `artifact?` (flagged) or
`not_identified` (beyond `--max-identify`), with confidence 0.

### Labels

| Label | Meaning |
|---|---|
| `cw`, `cw_keyed` | unmodulated or keyed carrier |
| `am_voice`, `nfm_voice`, `wfm_broadcast` | analog |
| `audio_fsk` | FFSK/AFSK data tones over FM |
| `fsk2`, `fsk4` | digital FSK, physical layer only (`alternatives` lists candidate systems) |
| `psk_linear` | PSK/QAM by symbol line (TETRA noted when 18 ksym/s) |
| `ook` | on-off keying |
| `ofdm`, `wideband` | OFDM by cyclic prefix; other wideband |
| `dmr`, `p25`, `dstar`, `pocsag`, `rs41`, `mpt1327`, `ax25` | confirmed by sync pattern and its period |
| `noise_like`, `unknown` | nothing usable / no rule matched |

### Features (all optional)

| Key | Meaning |
|---|---|
| `fs`, `seconds` | channel sample rate and analysed length |
| `snr_db`, `spec_snr_db` | in-band SNR while active; peak PSD over noise |
| `duty`, `n_bursts`, `burst_ms_median`, `burst_ms_max`, `burst_period_ms`, `burst_period_cv`, `analysed_bursts` | activity |
| `center_offset_hz`, `bw99_hz`, `bw10_hz`, `line_fraction` | occupancy |
| `env_ratio`, `env_ratio_ce_expected`, `env_excess` | envelope test: excess ≈ 0 means constant envelope |
| `fm_dev_hz`, `fm_std_hz` | discriminator statistics |
| `fsk_line_hz`, `fsk_line_snr`, `symbol_rate`, `symbol_rate_nominal`, `symbol_rate_coherence`, `symbol_rate_alternatives`, `symbol_rate_rejected` | symbol rate |
| `fsk_levels`, `fsk_levels_hz`, `fsk_shift_hz`, `fsk_mod_index` | FSK levels |
| `sq_line_hz`, `sq_line_snr` | \|z\|² symbol line (linear modulations) |
| `ctcss_hz`, `ctcss_snr`, `audio_voice_ratio`, `audio_tones`, `pilot19k_snr` | FM audio |
| `audio_tone_peaks_hz`, `audio_fsk_tones_hz`, `audio_fsk_tone_share`, `audio_fsk_baud`, `audio_fsk_baud_snr` | FFSK/AFSK |
| `env_voice_ratio` | AM audio |
| `ook_pulses`, `ook_unit_us`, `ook_baud`, `ook_manchester_fraction`, `ook_pulses_per_burst` | OOK |
| `period_ms`, `period_corr` | activity periodicity |
| `ofdm_tu_us`, `ofdm_cp_corr`, `ofdm_cp_ratio` | OFDM |
| `lte_cp_corr`, `lte_cp_ratio` | cyclic-prefix correlation at 66.7 µs (LTE / NR 15 kHz) and its ratio to the surrounding lags |
| `empty`, `weak`, `weak_continuous` | analysis limits hit |

## `rfscout.identify/1` (`identify`)

`file`, `f_center_hz`, `channel_fs_hz`, `bands`, `flags`, `classification`, `protocols`,
`protocol_search`, `features`, `elapsed_s`. These fields mean the same as in a scan `SIGNAL`.

## `rfscout.survey/1` (`survey`)

`range_hz`, `seconds_per_tile`, `fs_hz`, `receiver` (`device` plus its gains), `bands` (overlapping band-plan entries), `tiles[]`
(`fc_hz`, `lo_hz`, `hi_hz`, `file`, `clip_fraction`, `warnings`), `signals[]` (as in scan),
`warnings[]`.

## `rfscout.verify/1` (`verify`)

`f_hz`, `width_hz`, `receiver`, `tunings[]` (`fc_hz`, `fs_hz`, `level_db`, `snr_db`, `maxhold_snr_db`, `peak_hz`),
`verdict` (text), optional `note`, and optional `gain_test` (`gain_step_db`, `lna_step_db` (same
value, kept for compatibility), `level_change_db`,
`floor_change_db`, `db_per_db`, `verdict`).

## `rfscout.watch/1` (`watch`) and `log.jsonl`

The result has `out` and `channels[]`. Each channel has `f_khz` plus the classification fields.

`OUTDIR/log.jsonl` holds one event per line, all with `ev`, `t` (unix time) and `local`:

| `ev` | Extra fields |
|---|---|
| `wait` | `start`, `seconds` |
| `start` | `fc`, `fs`, `seconds`, `receiver` |
| `stdout_mode` | `crlf_repair` |
| `peaks` | once a minute: `top` [[MHz, dB]...], `cand` |
| `open` | `f_khz`, `snr_db`, `width_khz` |
| `close` | `f_khz`, `samples`, `seconds` |
| `identify` | `f_khz`, `label`, `confidence`, `summary`, `protocols` |
| `identify_error` | |
| `stat` | every 30 s: `backlog_s` (worst input backlog; should stay near 0), `proc_s`, `samples_s`, `open` |
| `restart` | the HackRF stream restarted after a USB hiccup |
| `overflow` | UHD: samples were lost (host too slow); `samples` delivered so far |
| `calibration` | UHD with `--ppm`/`--pps-cal`: the correction in use (`ppm`, `source`, PPS statistics). Also written by `sweep log` |
| `done` | |

Per channel the watcher writes:
* `ch_<kHz>.c64` (complex64);
* `ch_<kHz>.sigmf-meta` (sample rate, centre frequency);
* `ch_<kHz>.idx`, with rows of `sample_offset unix_time` written at every block, so gaps between
  activity periods can be reconstructed.

## `rfscout.sweep/1` (`sweep analyze`)

`run`, `intervals`, `hours`, `bins`, `bin_hz`, and `emitters[]`. Each emitter has:

| Field | Meaning |
|---|---|
| `f_hz`, `f_peak_hz`, `f_lo_hz`, `f_hi_hz`, `width_hz` | frequency and extent |
| `duty_mean` | mean duty of the busiest bin |
| `frac_intervals_on`, `n_intervals_on` | how many intervals had activity |
| `peak_db_over_floor` | strongest level seen |
| `first_h`, `last_h` | hours since start of first and last activity |
| `kind` | `continuous`, `intermittent` or `rare` |
| `flags` | for example `sweep_grid` |
| `bands` | band-plan names |

## Other schemas

| Schema | Fields |
|---|---|
| `rfscout.passes/1` | `start`, `hours`, `min_el_deg`, `passes[]` (`satellite`, `norad`, `aos`/`tca`/`los` as ISO local time plus `_unix`, `max_el_deg`, `az_aos_deg`, `az_tca_deg`, `az_los_deg`, `range_tca_km`, `tle_age_days`, optional `doppler_aos_hz`/`doppler_los_hz`) |
| `rfscout.doctor/1` | `version`, package versions, `tools`, `devices[]` (HackRF), `uhd` (`tools.uhd` library path, `devices[]` with `serial`, `product`, `name`, `type`), `ok` |
| `rfscout.bands/1` | `f_hz`, `bands[]` |
| `rfscout.calibrate/1` | `ppm` (negative = receiver clock slow), `ppm_err`, `edges`, `span_s`, `jitter_ns`, `rejected`, `source` (`pps`), `device_name` |
| `rfscout.capture/1` | `path`, `fc`, `fs`, `samples`, `start_unix`, `device` plus its gains (`lna`/`vga`/`amp` or `gain`/`antenna`), `format`, `meta`; UHD also `overflows`, `device_name`, `correction`. With a frequency correction the receiver settings (here and in `receiver` of survey/verify, `params.json` of sweep log, the sidecar) add `ppm`, `ppm_source` (`manual` or `pps`) and, if measured, `ppm_err` |
| `rfscout.synth/1` | `kind`, `path`, `fs_hz`, `seconds` |
| `rfscout.selftest/1` | `snr_db`, `passed`, `total`, `results[]` |
