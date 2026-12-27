# Changelog

## Unreleased

- **USRP at up to 61.44 Msps on Windows.** With a released UHD, rfscout now asks for 3834 samples per
  packet, so that each packet takes one USB read instead of two. A UHD library that uses WinUSB's
  RAW_IO mode needs no such limit; `doctor` reports it (`raw_io`). Streams above 20 Msps now use 512
  USB buffers instead of 256.
- **Weak short transmissions.** `scan` and `survey` now search every sample for narrow bursts of about
  0.05-2 s that are too weak for single spectra (e.g. a 433 MHz sensor that sends 0.5 s once a
  minute). Such signals carry `burst_times_s` and, when regular, `period_s`. Use recordings of a
  few minutes: `survey --seconds 180`. `scan --no-weak-bursts` turns the search off.
- **Fewer false identifications.** Pulses of switching power supplies are no longer reported as OFDM
  (DAB): a real cyclic prefix repeats once, a pulse train again and again. DAB, DVB-T and Wi-Fi are named with
  confidence only when the width fits. AX.25 and MPT1327 are not searched on bare carriers, whose mains hum
  could look like HDLC flags.
- **LTE next to the receiver's DC spike is identified again.** The spike could be analysed instead of the
  signal, or stop the identification with "up and down must be >= 1".
- **Low level warning** when the samples of an 8-bit recording stay below 1 ADC step rms. Measured
  on a steady carrier with a HackRF: 1.5 dB of SNR lost at 0.94 steps, 7 dB at 0.74.
- **LTE carriers are reported as one signal.** `scan` and `survey` used to cut a carrier wider than
  about 400 kHz into dozens of false OOK/FSK signals. A wide block is now merged when its cyclic
  prefix confirms 15 kHz OFDM, and the summary names the LTE channel width that fits. Not done
  with `--no-identify`.
- **Aliases of strong signals.** `survey` and `sweep analyze` (HackRF) flag `alias_of:<f>` when a much
  stronger signal of similar width sits exactly one sample rate away. `verify` now uses a 1.25x
  higher sample rate for its second tuning; before, an alias passed the retune test as real.
- **`scan` and `survey` no longer stop on one odd signal.** A short signal with a low symbol rate could
  raise "zero-size array" and lose the whole result. That case is fixed, and any other failure
  on a single signal is now a warning in the result.
- **macOS stays awake** during `watch` (also while it waits for `--start`) and `sweep log`, through
  `caffeinate`. Before, only Windows was kept awake.
- **UHD sweep image rejection.** `sweep log --device uhd` measures every frequency from both sides
  of an LO (one LO below, one above) and keeps the lower value, so IQ images of strong signals
  and baseband spurs no longer appear as emitters. Each tuning uses both sides of its spectrum,
  so a sweep needs only one or two more tunings than before.
- **Frequency correction.** `rfscout calibrate --device uhd` measures the reference error in ppm
  against a 1 PPS input (GPS module). Live commands take `--ppm X` (known value; HackRF too, except
  `sweep log`) or `--pps-cal [SECONDS]` (UHD: measure first, then correct). The radio is tuned to
  f/(1+ppm), and the correction is stored in sidecars, results and sweep params.
- **PPS on either time source.** The PPS is looked for on `external` and then on `gpsdo`, where some
  FPGA images for B210 clones put the on-board GPS module. The result names it (`time_source`).
- UHD streams above 20 Msps ask for 16360-byte USB frames; with UHD's default size a Windows host
  lost most of a 30.72 Msps stream.
- **USRP B200/B210 support (UHD)**, including clones. `--device uhd` (or `RFSCOUT_DEVICE=uhd`) on
  `capture`, `survey`, `verify`, `watch` and `sweep log`. The UHD C library is loaded with
  ctypes, so no Python UHD bindings are needed. One `--gain` setting, plus `--antenna` and
  `--uhd-args`. Recordings are cs16. The master clock is chosen for even decimation.
  `sweep log` retunes the radio itself (30.72 Msps per tuning, 4 FFTs averaged per row).
- Recording sidecars now name the receiver (`core:hw`, `rfscout:device`, gains) and its clock
  grid; `scan`/`identify` flag clock harmonics on that grid.
- `doctor` lists UHD devices as well as HackRFs.
- `sweep analyze` adds the `sweep_grid` flag only for hackrf_sweep runs.
- cs16 clipping is detected from 32000 up (12-bit ADCs scaled by UHD top out at 32752).

## 0.1.0 (unreleased)

First public version.

- `scan` / `identify`: detection (mean, median and max-hold spectra), artifact flags, feature
  extraction, protocol sync search, explainable rule-based classification, JSON output.
- Protocol identification by frame sync (no content decoding): DMR (BS/MS/direct mode), P25,
  D-STAR, POCSAG, MPT1327, AX.25, RS41, CC1101 / Si443x default sync words.
- Live HackRF commands: `capture`, `survey`, `verify` (retune and gain-step tests), `watch`
  (unattended multi-channel recorder with automatic identification), `sweep log`.
- Offline: `sweep analyze`, `passes` (TLE pass prediction with Doppler), `bands`, `synth`, `selftest`.
