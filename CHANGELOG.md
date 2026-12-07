# Changelog

## 0.1.0 (unreleased)

First public version.

- `scan` / `identify`: detection (mean, median and max-hold spectra), artifact flags, feature
  extraction, protocol sync search, explainable rule-based classification, JSON output.
- Protocol identification by frame sync (no content decoding): DMR (BS/MS/direct mode), P25,
  D-STAR, POCSAG, MPT1327, AX.25, RS41, CC1101 / Si443x default sync words.
- Live HackRF commands: `capture`, `survey`, `verify` (retune and gain-step tests), `watch`
  (unattended multi-channel recorder with automatic identification), `sweep log`.
- Offline: `sweep analyze`, `passes` (TLE pass prediction with Doppler), `bands`, `synth`, `selftest`.
