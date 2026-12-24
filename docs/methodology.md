# Methodology and field lessons

This document explains how rfscout decides what a signal is. Most of the "why" comes from
mistakes made while surveying VHF/UHF bands with a HackRF One. Each section says what fooled us
and what the tool now does about it.

## 1. Receiver artifacts come first

A HackRF shows many lines that are not transmissions. Rule them out before analysing modulation.

| Artifact | How it looks | How rfscout handles it |
|---|---|---|
| DC / LO leakage | A spike exactly at the tuned centre | `dc_spike` flag. `survey` tunes so that the range of interest never contains the centre. |
| Clock harmonics | Narrow, steady, unmodulated lines **exactly** on multiples of 10 MHz, sometimes 2.5 MHz (300, 307.5, 440 MHz, ...). They sit exactly on the grid because tuning uses the same reference. | `clock_harmonic` flag. They are radiated inside the box, so they survive a retune test; only a 50-ohm terminator in place of the antenna proves it. |
| Band-edge junk | Short wideband bursts and false carriers in the outer ~8 % of the captured band, all night long | `band_edge` flag |
| IQ image | A weak copy of a strong signal mirrored around the centre | `iq_image_of` flag (mirror ≥ 20 dB stronger) |
| Level too low | Noise below 1 ADC step rms; weak signals vanish while everything looks clean | `low level` warning (8-bit recordings). Raise the gain. |
| Alias | A copy of a strong signal exactly one sample rate away (8 MHz in `survey`, 20 MHz in hackrf_sweep) | `alias_of` flag in `survey` and `sweep analyze`. `verify` changes the sample rate between its two tunings, so an alias moves. |
| Wi-Fi leaking into the IF | Wideband bursts every **102.4 ms** (the beacon interval), at frequencies that move when the receiver is retuned | Burst period checked in classification. `verify` retune test. Fix: move the HackRF away from the router. |
| Overload | Many new lines appear at once when one strong transmitter keys up (one 30 s burst produced a dozen products across 160 MHz) | `overload` warning from the ADC clip rate. `verify --gain-test`: intermodulation changes 2-3 dB per dB of gain. |
| Start-up transient | An "event" at exactly t = 0 of every capture | `--skip 0.25` s by default |
| hackrf_sweep grid | Narrow always-on lines on a 2.5/5 MHz grid in sweep data only, absent in IQ | `sweep_grid` flag. Confirm in IQ before believing. |

Local interference is the second big class. Switching power supplies, USB and displays make
**combs** of equally spaced lines (e.g. every 355.8 kHz across 30-90 MHz and again at 233-245 MHz)
or rows of humps that drift together. rfscout finds arithmetic progressions of ≥ 5 lines and flags
them `comb`.

Two tests settle most doubts:

* **Retune test** (`verify`). Capture with the receiver tuned to two different offsets. A real
  signal stays at the same absolute frequency and level. Mixing products, images and IF leakage
  move or vanish.
* **Gain-step test** (`verify --gain-test`). Drop the LNA by 8 dB. A linear signal drops about
  8 dB. A third-order intermodulation product drops 16-24 dB.

## 2. Detection

* The spectrogram uses about 1.5 kHz resolution by default. Long files are sub-sampled to
  ≤ 6000 frames.
* Three spectra are searched, each against a running median of itself:
  * the **mean** finds weak continuous signals (averaging gain);
  * the **median** finds the same while ignoring impulsive interference that lifts the mean
    everywhere;
  * the **max-hold** finds short bursts.

  An early version compared the mean with a median-based floor. During Wi-Fi leakage this turned
  an entire 8 MHz capture into one "signal".
* Duty cycle is measured per detection against the median floor.
* **Lesson from trigger recorders.** A recorder that learns its noise floor at start-up becomes
  blind to any signal that was already on the air. Floors here come from medians across
  frequency, and long recordings (`watch`) use running medians.

## 3. Channel extraction

One FFT per block feeds every channel (overlap-save, 1/16 overlap, block about 0.16 s,
5-smooth size). Each channel takes K bins, applies a raised-cosine taper and runs a small inverse
FFT. Two details make the output **phase-continuous**, which symbol-rate and FM measurements need:

1. The taper has a linear phase (a delay of half the overlap). Its impulse response therefore
   stays causal inside the discarded overlap instead of wrapping around the block. Without it,
   the instantaneous frequency jumped by about 400 Hz at every block joint.
2. Each block is multiplied by `exp(-2j*pi*k0*(start mod NB)/NB)`, which continues the mixing
   oscillator across blocks.

Verified: a pure tone shows < 0.5 Hz standard deviation of instantaneous frequency. At 8 Msps,
recording a channel at 50 ksps uses about 18 % of one desktop CPU core.

## 4. Features

| Feature | Method | Why |
|---|---|---|
| Noise level | Low percentile of the smoothed channel PSD inside the flat part of the filter | Robust while ≥ 5 % of the channel is noise; ignores filter stopbands of pre-filtered files |
| Occupied bandwidth | 99 % of the excess power in the cluster connected to the strongest bin | Isolated noise bins far away used to stretch a carrier's width to kilohertz |
| Line fraction | Share of excess power within ±3 bins of the peak | Separates a carrier with phase-noise skirts from a modulated signal |
| Activity | 0.5 ms power against the noise, long bursts preferred | Short blips (noise, interference) diluted every statistic of rarely active signals |
| Constant envelope | std/mean of \|z\|² compared with the value expected for constant envelope plus noise at the measured SNR, `sqrt(2s+1)/(s+1)` | Raw std/mean is 0.55 for FM at 7 dB SNR and 1.0 for Gaussian noise, so it cannot be judged without the SNR |
| Symbol rate | Spectral line of the transition train of the **hysteresis-sliced** FM discriminator | Plain slicing turns noise into glitch pairs and puts the strongest line at 2× the rate |
| Harmonic resolution | For f, f/2, f/3, f/4: re-slice with smoothing matched to that rate and measure how coherent the transition instants are with the grid; take the lowest coherent rate | The strongest line is often a harmonic. Coherence is about 1 for the true rate and its multiples, about 0 for sub-multiples. |
| FSK levels | Histogram of the discriminator sampled at symbol centres | 2 vs 4 levels; 3 with a centred middle level means GFSK intersymbol interference |
| CTCSS | Discriminator spectrum 60-260 Hz, refined with a long FFT | A CTCSS tone makes the sliced discriminator toggle at 2× its frequency, which looks like 254 Bd FSK. Such rates are rejected. |
| Voice shape | Energy 300-3000 Hz vs 4-9 kHz in the discriminator (FM) or the envelope (AM) | AM is decided by the envelope shape being much stronger than the discriminator's |
| FFSK/AFSK | Histogram of the audio's instantaneous frequency (Hilbert transform, 700-3200 Hz) → tone pair and baud | Tone audio through FM also produces "symbol rate" lines at 2× the tone. MSK-like FFSK (1200/1800 Hz) can show a single smeared peak, so the standard pairs are also tried and only sync words can confirm. |
| OOK unit | Pulse and gap widths at 10 µs resolution; base unit = median of the shortest cluster; Manchester if only 1T/2T | Garage remotes, sensors, meters |
| Period | Autocorrelation of the activity series | TDMA (DMR 30/60 ms), beacons (102.4 ms) |
| OFDM | Peak of \|autocorrelation\| at the useful symbol time Tu (cyclic prefix) | Tu identifies the system: 66.7 µs LTE, 1 ms DAB, 896 µs DVB-T 8k, 3.2 µs Wi-Fi |

## 5. Protocol identification without decoding

The tool searches frame syncs in hard symbols and accepts a protocol only if the hits **repeat
with the protocol's own period**, within 3 symbols (absolute tolerance). This rule came from a
false D-STAR detection: a plain carrier with noise produced 4 sync matches seconds apart.

| Protocol | Pattern | Period |
|---|---|---|
| DMR | 48-bit syncs (BS/MS/direct mode, voice/data) as ±3 symbols | 30 ms (BS) / 60 ms (MS) |
| P25 Phase 1 | Frame sync 0x5575F5FF77FF | 180 ms |
| D-STAR | 24-bit frame sync | 2016 bits = 420 ms |
| POCSAG | 0x7CD215D8 | 544 bits per batch |
| RS41 | 64-bit whitened header | 1 s |
| MPT1327 | SYNC 0xC4D7 / SYNT 0x3B28 in FFSK bits | multiples of 64 bits |
| AX.25 | Back-to-back HDLC flags after NRZI decoding | flag density |
| Chip default sync | After a 1010 preamble, the bits shared by most packets → sync word; CC1101 0xD391, Si443x 0x2DD4 | consensus across packets |

DMR voice and data syncs are bitwise complements of each other. Telling voice from data
therefore depends on polarity. Inverted twins are suppressed when the non-inverted pattern is
present.

## 6. Classification

The rules run in a fixed order:
1. confirmed protocol;
2. wideband: broadcast FM pilot, OFDM numerology, Wi-Fi beacon period;
3. carrier (CW / keyed CW);
4. data tones over FM;
5. digital FSK (2/4 levels, GMSK-like when h ≈ 0.5);
6. OOK;
7. AM voice, then NFM voice, then linear PSK (TETRA 18 ksym/s);
8. unknown, with the measured description.

Confidence drops when the symbol rate is ambiguous. Alternatives list the systems that share the
physical layer, for example 4FSK 4800 sym/s: DMR, P25, NXDN 9600, YSF.

## 7. Satellites

`passes` propagates TLE mean elements with J2 secular terms, which is good to about ±30 s around
the epoch, plenty for scheduling. One useful test needs no TLE at all: during a pass the received
frequency always **falls**. A burst source whose frequency rose by 19 kHz over 10 minutes, every
~95 minutes, looked like a satellite from its period. It was a ground transmitter warming up.
