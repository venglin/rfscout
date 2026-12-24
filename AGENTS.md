# rfscout for AI agents

This file is for agents (and the people who supervise them) that use rfscout to survey radio
bands and identify signals. Read [README.md](README.md) for what the tool does. The output format
is in [docs/json-output.md](docs/json-output.md).

## Ground rules

1. **Receive only. Identify, do not decode content.** rfscout reports physical-layer parameters
   and protocol names. Do not add code or steps that extract message content, names, phone
   numbers, IDs or positions from other people's transmissions. The one exception is broadcast
   telemetry meant for the public, such as radiosonde weather data, and only if the user asks.
2. **Never publish the user's location.** Recordings, frequency lists of local transmitters and
   pass predictions can all reveal where the user lives. Keep them local unless the user
   explicitly says otherwise.
3. **One program can use a receiver at a time.** Before a live command, make sure no other job
   (a running `watch` or `sweep log`) holds the device. Do not run live commands in parallel.
4. Laws differ by country. Some forbid even disclosing that certain transmissions exist (for
   example military, police or air traffic). Report findings to the user, not to third parties.

## Calling convention

* Always pass `--json`. Results go to stdout. Progress and event logs go to stderr.
* Add `--out-json PATH` to keep a copy of the result.
* Exit codes:

  | Code | Meaning |
  |---|---|
  | 0 | ok |
  | 1 | error (bad file, nothing matched) |
  | 2 | bad usage |
  | 3 | receiver (HackRF tools / UHD library or device) not available |
  | 130 | interrupted |

* Every JSON result has a `schema` field (`rfscout.scan/1`, ...). Check it before parsing.
* Frequencies are in Hz in JSON. On the command line they accept suffixes (`433.92M`).
* Long jobs (`watch`, `sweep log`) block until they finish. Run them in the background and read
  their `log.jsonl` (one JSON event per line) to follow progress. `watch` prints the same events
  to stderr unless you pass `--quiet`.

## Recipes

**Preflight.** Run this once per session:
```bash
rfscout doctor --json      # ok=true means tools and a device were found; exit 3 otherwise
                           # a USRP B200/B210 shows under "uhd": pass --device uhd to live
                           # commands (or set RFSCOUT_DEVICE=uhd); its gain is --gain, not --lna/--vga
rfscout calibrate --device uhd --json   # UHD with GPS PPS: reference error in ppm; then pass
                                        # --ppm <value> (or --pps-cal) to live commands when exact
                                        # frequencies matter (Doppler, channel raster checks)
```

**What is on this band right now?** Each tile covers about 3.2 MHz at 8 Msps, about 10 s per tile:
```bash
rfscout survey --range 433.05M:434.79M --seconds 10 --json
```

**Analyse an existing recording:**
```bash
rfscout scan rec.cs8 --freq 868M --rate 8M --json            # all signals
rfscout scan rec.cs8 --no-identify --json                     # detection only, fast
rfscout identify rec.cs8 --at 868.3M --width 100k --json      # one signal, full evidence
rfscout identify ch_403500.c64 --json                         # narrowband file (sidecar gives fs/fc)
```

**Is it real?** Run this before reporting an unusual signal:
```bash
rfscout verify --at 303.698M --width 25k --gain-test --json
```
Then read `verdict`, `note` and `gain_test.verdict`:
* A clock harmonic passes the retune test, because it is radiated inside the receiver. The
  `clock_harmonic` flag and the `note` field cover that case.
* Only the user can do the definitive check: swap the antenna for a 50-ohm terminator. Suggest
  it; you cannot do it yourself.

**Find intermittent users of a band.** Run over hours, then pick targets:
```bash
rfscout sweep log --range 400M:470M --hours 8 --out night/ --quiet      # background job
rfscout sweep analyze night/ --out night_an/ --json
```
Then record the interesting emitters with `watch`, or capture and `identify` them.

**Record whatever appears.** Radiosondes, a repeater, an ISM band overnight:
```bash
rfscout watch --freq 403M --start 11:15 --end 14:30 --out sondes/ --quiet --json
```
Each closed channel is identified automatically; look for `ev: "identify"` in `log.jsonl`.

## Interpreting results

* `classification.label` is the answer. `classification.confidence` is a rough guide:

  | Range | Meaning |
  |---|---|
  | ≥ 0.85 | a protocol sync confirmed it, or the physical layer is unambiguous |
  | 0.55-0.75 | physical layer only; read `alternatives` |
  | ≤ 0.4 | weak evidence; describe what was measured, do not name a system |

* `classification.evidence` holds the measurements. Quote them when you report.
* `protocols` lists confirmed sync-word identifications with hit counts and spacing.
  `protocol_search` holds the raw search results, including near misses.
* `flags` on a signal are artifact suspicions, not verdicts:

  | Flag | Meaning | What to do |
  |---|---|---|
  | `dc_spike` | at the tuned centre | ignore; retune if something might hide there |
  | `band_edge` | outer 8 % of the capture | recapture with the signal nearer the centre |
  | `clock_harmonic:<f>` | on the receiver's clock grid (HackRF: 2.5 MHz; USRP: 40 MHz and master clock), narrow, steady | almost always the receiver itself |
  | `iq_image_of:<f>` | mirror of a much stronger signal | ignore unless `verify` says otherwise |
  | `alias_of:<f>` | fits a much stronger signal exactly one sample rate away (`survey`, `sweep analyze`) | ignore unless `verify` says it is real |
  | `comb:<spacing>` | one of ≥ 5 equally spaced lines | local interference (power supplies, USB, displays) |
  | `sweep_grid` (sweep analysis) | on the hackrf_sweep tuning grid | artifact unless seen in IQ |

* `found_by: burst_average` marks weak, short transmissions found by averaging. `snr_db` below 0 is normal
  there; trust the number of bursts and `period_s`. The label is `unknown` unless a protocol
  sync confirmed it; the last line of `evidence` holds the unreliable guess. To look for sensors, use
  `rfscout survey --range 433.05M:434.79M --seconds 180 --json`.
* A `low level` warning means the gain is too low. Raise it and repeat before reporting an empty band.
* Capture-level `warnings` such as `overload` mean the whole result is suspect. Lower the gain
  (`--lna 16`, no `--amp`) and repeat.
* `symbol_rate_alternatives` in the features means harmonic ambiguity (for example 4000 vs
  12000 Bd). Report both unless a protocol sync settled it.
* A frequency that **rises** during a session is not a satellite: Doppler always makes it fall.
  `passes.frequency_trend_test` checks this.

## Good habits

* State what was measured, then what it probably is: "4FSK 4800 sym/s with DMR base-station sync
  every 30 ms → DMR repeater". Do not claim more than the evidence shows.
* Absence of a detection is not absence of a signal. Short captures miss intermittent users;
  use `sweep log` or `watch` for hours.
* Keep recordings out of version control. The default `.gitignore` excludes them.
* For a reproducible check of the toolchain, run `rfscout selftest --json`. It needs no hardware.

## Library use

```python
from rfscout import iq, scan
with iq.open_iq('rec.cs8', fs=8e6, fc=433.92e6) as f:
    res = scan.scan(f)                     # same dict as `rfscout scan --json`
for s in res['signals']:
    print(s['f_hz'], s['classification']['label'])
```
