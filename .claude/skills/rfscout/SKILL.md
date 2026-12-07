---
name: rfscout
description: Survey radio bands with a HackRF One and identify signals (DMR, D-STAR, P25, POCSAG, MPT1327, AX.25, radiosondes, FSK/OOK devices, OFDM, analog voice), check whether a line is a receiver artifact, run unattended recordings and sweeps, predict satellite passes. Use when the user asks what is on a frequency or band, wants a recording analysed, or wants to monitor a band.
---

Use the `rfscout` CLI with `--json`. Read AGENTS.md in this repository before the first live
command; it has the recipes, the meaning of every flag and confidence level, and the rules:

- Receive only. Identify systems; never decode message content of other people's traffic.
- Never send recordings, local frequency lists or the user's location anywhere.
- One live command at a time (the HackRF is a single device); run `rfscout doctor --json` first.
- Long jobs (`watch`, `sweep log`) go to the background; follow their `log.jsonl`.
- Before reporting an unusual signal, run `rfscout verify --at F --gain-test --json` and check the
  artifact flags (`clock_harmonic`, `iq_image_of`, `comb`, `band_edge`, `dc_spike`).
- Report what was measured (evidence) and then what it probably is; quote `confidence`.
