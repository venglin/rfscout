# rfscout

**Scan the radio spectrum with a HackRF One or a USRP B200/B210 and find out what is on the air.**

rfscout turns an SDR recording, or a live receiver, into a list of signals. Each signal gets a
label, a confidence and the evidence behind it. For example:

```
$ rfscout synth mix --out demo.cs8          # four synthetic transmitters in 2 MHz
$ rfscout scan demo.cs8
demo.cs8: fc 433.9200 MHz, fs 2.000 Msps, 4.0 s, RBW 1953 Hz, clipped 0.000%
          MHz  bw kHz   SNR  duty  label          conf  summary / flags
     433.3200    11.7  57.2  1.00  dmr            0.97  DMR (ETSI TS 102 361), 4FSK 4800 sym/s, 2-slot TDMA; base station / repeater
     433.7200    19.5  57.9  1.00  nfm_voice      0.75  analog narrowband FM, voice-band audio, CTCSS 127.3 Hz
     434.1718    25.4  54.0  1.00  pocsag         0.97  POCSAG paging, 2FSK
     434.4700     7.8  52.1  1.00  cw             0.85  unmodulated carrier
```

It was built from many nights of hunting signals with a HackRF One, and a lot of what it knows
came from those nights. It knows which "signals" are the receiver's own artifacts, such as clock
harmonics, the DC spike, IQ images, band-edge junk, interference combs and Wi-Fi leaking into
the IF. It flags them, so time goes into real transmissions. It names systems by their frame syncs
(DMR, P25, D-STAR, POCSAG, MPT1327, AX.25, RS41 radiosondes, transceiver-chip default sync words).
It never decodes anyone's message content.

It is made for **humans and AI agents** alike. Every command prints a readable table, or stable
JSON with `--json`. Commands are non-interactive and use meaningful exit codes. See
[AGENTS.md](AGENTS.md).

* Pure Python: **numpy + scipy** only (matplotlib optional for PNGs).
* HackRF access goes through the stock `hackrf_transfer` / `hackrf_sweep` tools; USRP B200/B210
  (and clones) through the UHD C library loaded with ctypes. No driver bindings to build.
* Offline analysis works on any SDR's recordings (cs8, cu8, cs16, cf32, SigMF).
* MIT licence.

## Install

```bash
pip install rfscout            # or, from a clone: pip install -e .[plot,test]
rfscout doctor                 # checks Python packages, HackRF tools and the device
rfscout selftest               # classifies 13 synthetic signal types, reports pass/fail
```

For live commands you need the HackRF tools on the PATH:
* Linux: `apt install hackrf`
* macOS: `brew install hackrf`
* Windows: PothosSDR, found automatically in `C:\Program Files\PothosSDR\bin`

Or set `RFSCOUT_HACKRF_BIN` to the folder that holds them.

### USRP B200 / B210 (UHD)

Install UHD 4.x with its FPGA images (Windows: the Ettus installer, found automatically in
`C:\Program Files\UHD\bin`; Linux: `apt install libuhd4.x uhd-host` then
`uhd_images_downloader`; macOS: `brew install uhd`). rfscout loads the UHD library directly;
set `RFSCOUT_UHD_LIB` if it lives elsewhere. Then add `--device uhd` to any live command, or set
`RFSCOUT_DEVICE=uhd`:

```bash
rfscout doctor                                               # lists HackRFs and UHD devices
rfscout capture --device uhd --freq 433.92M --rate 8M --gain 50 --out cap.cs16
rfscout sweep log --device uhd --range 144M:182M --hours 4 --bin 6.25k --out vhf/
```

Differences from the HackRF:
* One RX gain, `--gain` (B210: 0-76 dB, default 50), instead of `--lna/--vga/--amp`.
  `--antenna` picks the port (`RX2` default, or `TX/RX`), `--uhd-args` the device
  (`serial=...`).
* Recordings are **cs16** (12-bit ADC) and their sidecar names the hardware and its clocks,
  so `scan` flags clock harmonics on the right grid (multiples of 40 MHz and of the master
  clock instead of the HackRF's 2.5 MHz).
* The master clock is picked so the FPGA decimation is even (8 Msps -> 32 MHz).
* `sweep log` retunes the radio (no hackrf_sweep equivalent): 30.72 Msps per tuning, about
  11.7 MHz used on each side of the LO, 4 FFTs averaged per measurement. Every frequency is
  measured once from an LO below it and once from an LO above it (a few ms apart), and the lower
  value is kept: IQ images of strong signals (e.g. FM broadcast mirrored above 108 MHz) and
  baseband spurs do not show up as emitters. Bursts shorter than the gap between the two
  measurements are undercounted. Around 25 sweeps/s for 40 MHz with 6.25 kHz bins
  (hackrf_sweep: about 200), with a much quieter floor. `--rate` changes the per-tuning sample rate.
  This does not remove intermodulation from front-end overload (fixed in RF, e.g. FM broadcast
  products above 108 MHz at high gain): lower `--gain` or use a band-stop filter for that.
* Above 20 Msps rfscout asks UHD for 16360-byte USB frames (`recv_frame_size`, `num_recv_frames` in
  `--uhd-args` override it).
* On Windows, released UHD versions (up to 4.11) read USB one transfer at a time, which with UHD's
  packet size limits a B210 to about 35 Msps. rfscout asks for 3834 samples per packet there and
  runs 61.44 Msps with less than 1 % lost. A UHD built with
  [this change](https://github.com/EttusResearch/uhd/pull/961) and libusb 1.0.30 uses WinUSB's RAW_IO
  mode and ran 61.44 Msps without loss. Point `RFSCOUT_UHD_LIB` at its `uhd.dll` and
  `UHD_IMAGES_DIR` at the FPGA images; the `uhd` part of `rfscout doctor` then shows `raw_io: true`.
* Opening the device takes about 6 s (the FPGA image is loaded each time).

**Frequency correction from GPS PPS.** A B2x0 with a 1 PPS signal on its PPS input (a GPS module,
built in on some clones) can measure its own reference error and correct it:

```bash
rfscout calibrate --device uhd                 # measure for 20 s: e.g. -0.897 ppm +-0.0004
rfscout capture --device uhd --pps-cal ...     # measure 10 s at start, then tune corrected
rfscout capture --device uhd --ppm -0.897 ...  # or apply a known value (also works for the HackRF,
                                               # except in sweep log)
```

The PPS is looked for on UHD's time source `external`, then on `gpsdo`: FPGA images for B210 clones
differ in where they put the on-board GPS module's PPS.

The correction scales every tuning by 1/(1 + ppm*1e-6), so the LO lands on the requested
frequency; it is recorded in the sidecar (`rfscout:ppm`, `rfscout:ppm_source`). Uncorrected, a
-0.9 ppm reference puts signals about 90 Hz high at 100 MHz and 980 Hz high at 1090 MHz. Checked on
FM broadcast carriers: corrected captures land within the measurement noise (tens of Hz) of the
50 kHz channel raster.

## Quick start

```bash
# What is on 433 MHz right now? (captures, analyses, deletes the recording)
rfscout survey --range 433.05M:434.79M --seconds 10

# Analyse a recording you already have
rfscout scan capture.cs8 --freq 439.5M --rate 8M --png capture.png
rfscout identify channel.c64 --rate 50k --freq 438.33M        # one narrowband signal
rfscout identify capture.cs8 --at 438.33M --width 12.5k         # one signal in a wideband file

# Is that line real, or the receiver?
rfscout verify --at 440M --width 5k --gain-test

# Unattended: record every signal that shows up on 400-406 MHz between 11:15 and 14:30
rfscout watch --freq 403M --start 11:15 --end 14:30 --out sondes/

# Which channels are busy overnight? (hours of hackrf_sweep, then analysis)
rfscout sweep log --range 400M:470M --hours 9 --out night/
rfscout sweep analyze night/ --plots --out night_report/

# Satellite passes (offline, from TLE files you downloaded)
rfscout passes --tle weather.txt --sat "METEOR-M2 3|METEOR-M2 4" --lat 51.51 --lon -0.13 --freq 137.9M
```

Frequencies accept suffixes: `433.92M`, `100k`, `2.4G`, `8e6`.

## Commands

| Command | Needs a receiver | What it does |
|---|---|---|
| `doctor` | no (checks it) | Versions, tool paths, connected HackRFs and UHD devices. Exit 3 if none. |
| `capture` | yes | Record IQ (HackRF cs8, UHD cs16) plus a SigMF-style `.sigmf-meta` sidecar. |
| `calibrate` | UHD + PPS | Measure the receiver's reference error (ppm) against a 1 PPS input (GPS). |
| `scan FILE` | no | Detect every signal, flag artifacts, identify each one. Optional PNG. |
| `identify FILE` | no | Detailed analysis of one signal: features, protocol search, evidence. |
| `survey` | yes | Capture a range in tiles that keep the DC spike out, then scan each tile. |
| `verify` | yes | Retune test (real signals stay put, artifacts move) and gain-step test (intermodulation changes 2-3 dB per dB). |
| `watch` | yes | Unattended multi-channel recorder for hours. A channel opens when a signal appears and closes when it goes quiet. Each recording is then identified. |
| `sweep log` / `sweep analyze` | log: yes | Duty-cycle logging over hours with constant memory, then emitter extraction with activity statistics and waterfalls. |
| `passes` | no | Satellite passes from TLEs with Doppler (Keplerian + J2, no dependencies). |
| `bands FREQ` | no | What a frequency is allocated to (informational ITU Region 1 / CEPT plan, extensible). |
| `synth KIND` | no | Write synthetic test signals (DMR, D-STAR, POCSAG, AX.25, OOK, OFDM, ...). |
| `selftest` | no | Classify synthetic signals and report pass/fail. |

`rfscout COMMAND --help` lists every option.

## How it works

```
recording / live stream
   -> spectrogram (~1.5 kHz RBW) -> detection on mean, median and max-hold spectra
   -> artifact flags (DC, band edge, clock grid, IQ image, combs, overload)
   -> one-pass FFT channelizer (phase-continuous) -> per-signal baseband
   -> features: occupied bandwidth, duty and bursts, envelope test, FM discriminator,
      symbol rate (+ harmonic resolution), FSK levels, CTCSS, voice-band shape,
      FFSK/AFSK tone pairs, OOK pulse unit, TDMA period, OFDM cyclic prefix
   -> protocol search (frame syncs, periodicity-checked)
   -> rule-based classification with confidence, evidence and alternatives
```

* **Explainable.** Every label lists the measurements behind it.
* **Conservative.** A protocol is named only when its sync word repeats with the protocol's own
  period (for example D-STAR every 420 ms, DMR every 30 ms). Otherwise the result is the physical
  layer, such as "2FSK, 4800 Bd, h=0.5", plus the systems that fit.

[docs/methodology.md](docs/methodology.md) explains the techniques and the field lessons behind
them. [docs/json-output.md](docs/json-output.md) documents the output.

## Validation

**Synthetic signals.** `selftest` and the unit tests cover 13 signal types at 10-20 dB SNR:
CW, AM, NFM+CTCSS, DMR BS/MS, D-STAR, RS41, POCSAG, MPT1327, AX.25, OOK Manchester, 2FSK packets
with a chip sync word, and OFDM.

**Real HackRF recordings** (Windows 11, HackRF One firmware 2023.01.1):

| Signal | Result |
|---|---|
| DMR base station | named DMR BS in every recording |
| D-STAR repeater | sync found in most bursts; GMSK 4800 in the others |
| Analog FM repeater | NFM, CTCSS 127.3 Hz exactly |
| MPT1327 control channel next to a DMR carrier | both named correctly |
| FFSK 1200 Bd serial modem | tones 1200/2400 Hz, 1206 Bd |
| 2FSK 4000 Bd telemetry | rate and shift measured |
| HackRF clock harmonics (300, 440 MHz) and the DC spike | flagged as artifacts |

All live commands were run against the device: `survey`, `verify`, `watch` (real time at
8 Msps, about 18 % CPU) and `sweep log`.

**Not yet confirmed on real signals:** P25, POCSAG, AX.25, RS41, OFDM numerology and AM voice.
These were tested on synthetic signals only. Field reports are welcome.

## Limitations

* Live work needs a HackRF One (8-bit ADC, about 50 dB dynamic range) or a UHD B200-series USRP
  (12-bit). The artifact knowledge (USB humps, sweep grid) comes from the HackRF; the B210 support
  is newer and was checked on one B210 clone. Recordings from other SDRs can be analysed offline.
* Classification is rule-based and tuned on the systems above. Unknown systems come out as a
  physical-layer description, not a name.
* Weak or short signals (under about 8 dB SNR, or a few ms) give uncertain symbol rates. The
  result says so: lower confidence, plus alternative rates.
* The band plan is informational. Check your national allocation table.

## Responsible use

rfscout is a **receive-only** survey and identification tool:
* It reports physical-layer parameters and protocol names, never message content.
* It does not decrypt anything.

Laws on what you may receive, record and disclose differ between countries. Some of them forbid
disclosing even the *existence* of certain transmissions. Know and follow yours. Recordings can
reveal where you live, so think before you publish them. The default `.gitignore` excludes them.

## Contributing

Issues and pull requests are welcome, especially:
* recordings of systems rfscout gets wrong (or a description of them);
* new sync patterns with their repetition period;
* support for other SDRs' live streams.

Run `pytest` and `rfscout selftest` before submitting.
