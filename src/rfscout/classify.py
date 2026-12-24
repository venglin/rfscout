"""Rule-based classifier: features (+ protocol hits) -> label, confidence, evidence.

Rules are deliberately simple and explainable: every result carries the evidence that produced
it, and alternatives when the physical layer fits several systems. Confirmed frame syncs win
over anything inferred from the physical layer.

Labels (``label``):
  cw, cw_keyed, am_voice, nfm_voice, wfm_broadcast, audio_fsk, fsk2, fsk4, psk_linear, ook,
  ofdm, wideband, noise_like, unknown, plus protocol names (dmr, p25, dstar, pocsag, rs41,
  mpt1327, ax25) when a sync/pattern search confirmed them.
"""
from __future__ import annotations

OFDM_TU = [  # (Tu in us, name)
    (3.2, 'Wi-Fi 802.11a/g/n/ac (20 MHz)'), (12.8, 'Wi-Fi 6 802.11ax'),
    (16.67, '5G NR 60 kHz SCS'), (33.33, '5G NR 30 kHz SCS'), (66.67, 'LTE / 5G NR 15 kHz SCS'),
    (224.0, 'DVB-T 2k'), (448.0, 'DVB-T 4k / DVB-T2'), (896.0, 'DVB-T 8k / DVB-T2'),
    (1000.0, 'DAB / DAB+ (mode I)'), (250.0, 'DAB mode II'), (125.0, 'DAB mode III'),
]

OFDM_MIN_BW = {'DAB': 1.5e6, 'DVB-T': 4.7e6, 'Wi-Fi': 16e6}      # occupied width of the narrowest variant


PROTO = {
    'DMR': ('dmr', 'DMR (ETSI TS 102 361), 4FSK 4800 sym/s, 2-slot TDMA'),
    'P25': ('p25', 'APCO P25 Phase 1, C4FM 4800 sym/s'),
    'D-STAR': ('dstar', 'D-STAR digital voice, GMSK 4800 bit/s'),
    'POCSAG': ('pocsag', 'POCSAG paging, 2FSK'),
    'RS41': ('rs41', 'Vaisala RS41 radiosonde, GFSK 4800 bit/s'),
    'MPT1327': ('mpt1327', 'MPT1327 trunking control channel, FFSK 1200 Bd'),
    'AX.25': ('ax25', 'AX.25 packet radio / APRS, AFSK 1200 Bd'),
    'chip-default-sync': ('fsk2', 'packet radio with a transceiver chip default sync word'),
}


LTE_BW = [(1.08e6, 1.4), (2.7e6, 3), (4.5e6, 5), (9e6, 10), (13.5e6, 15), (18e6, 20)]   # occupied Hz, channel MHz


def is_lte(F: dict) -> bool:
    return F.get('lte_cp_ratio', 0) > 5 and F.get('lte_cp_corr', 0) > 0.015


def _fsk_candidates(levels: int, rate: float | None, dev: float, bw: float) -> list[str]:
    c = []
    r = rate or 0
    if levels == 4 and abs(r - 4800) < 100:
        c = ['DMR', 'P25 Phase 1', 'NXDN 9600', 'Yaesu System Fusion (C4FM)']
    elif levels == 4 and abs(r - 2400) < 60:
        c = ['NXDN 4800 (6.25 kHz)', 'dPMR / DMR Tier I (6.25 kHz)']
    elif levels == 2 and abs(r - 4800) < 100:
        c = ['D-STAR (GMSK)', 'radiosonde (RS41 / DFM / M10 family)', 'packet data modem']
    elif levels == 2 and r in (512, 1200, 2400):
        c = ['POCSAG pager' if 3000 < dev < 6000 else 'FSK data modem']
    elif levels == 2 and r >= 9600:
        c = ['ISM/SRD packet radio (sensor, alarm, meter, remote control)']
    return c


def classify(F: dict, P: dict | None = None, ids: list | None = None) -> dict:
    ev: list[str] = []
    alt: list[str] = []
    if F.get('empty') or F.get('weak'):
        return {'label': 'noise_like', 'confidence': 0.5, 'summary': 'no usable energy above the noise', 'evidence': []}
    bw = F.get('bw99_hz', 0.0)
    bw10 = F.get('bw10_hz', 0.0)
    duty = F.get('duty', 0.0)
    exc = F.get('env_excess', 0.0)
    rate = F.get('symbol_rate_nominal') or F.get('symbol_rate')
    lv = F.get('fsk_levels', 0)
    ev.append(f"bw99 {bw/1e3:.2f} kHz, duty {duty:.2f}, SNR {F.get('snr_db', 0):.0f} dB, envelope excess {exc:+.2f}")

    # 1. confirmed protocol patterns
    for r in ids or []:
        lab, desc = PROTO.get(r['protocol'], (r['protocol'].lower(), r['protocol']))
        e = list(ev) + [f"{r['detail']}: {r['hits']} hits" + (f", spacing {r['spacing_ms']} ms" if r.get('spacing_ms') else '')]
        conf = 0.97 if r['hits'] >= 4 else 0.85
        summ = desc
        if lab == 'dmr':
            role = 'base station / repeater' if 'BS' in r['detail'] else 'handheld / mobile' if 'MS' in r['detail'] else 'direct mode' if 'DM' in r['detail'] else ''
            summ = f"{desc}; {role}" if role else desc
        if r['protocol'] == 'chip-default-sync':
            summ = f"{desc} ({r['detail']})"
        return {'label': lab, 'confidence': conf, 'summary': summ, 'evidence': e}

    # 2. wideband
    if bw > 150e3:
        tu, ratio = F.get('ofdm_tu_us'), F.get('ofdm_cp_ratio', 0)
        if F.get('pilot19k_snr', 0) > 20 and bw < 300e3:
            return {'label': 'wfm_broadcast', 'confidence': 0.9, 'summary': 'broadcast FM (19 kHz stereo pilot)',
                    'evidence': ev + [f"pilot x{F['pilot19k_snr']:.0f}"]}
        if is_lte(F):
            occ, ch = min(LTE_BW, key=lambda b: abs(b[0] - bw) / b[0])
            fit = f", occupied width fits a {ch:g} MHz LTE channel" if abs(occ - bw) / occ < 0.12 else ''
            return {'label': 'ofdm', 'confidence': 0.85, 'summary': f"OFDM, Tu 66.7 us -> LTE / 5G NR 15 kHz SCS{fit}",
                    'evidence': ev + [f"cyclic-prefix correlation {F['lte_cp_corr']:.3f} (x{F['lte_cp_ratio']:.0f}) at 66.7 us"]}
        if tu and ratio > 4 and F.get('ofdm_repeat_ratio', 0) > 0.3:
            return {'label': 'wideband', 'confidence': 0.6,
                    'summary': f"pulses repeating every {tu:.0f} us ({1e6 / tu:.0f} Hz): probably a switching power supply or other local interference",
                    'evidence': ev + [f"autocorrelation peaks at {tu:.1f} us and, {F['ofdm_repeat_ratio']*100:.0f}% as high, at twice that: not a cyclic prefix"]}
        if tu and ratio > 4:
            near = min(OFDM_TU, key=lambda t: abs(t[0] - tu) / t[0])
            name = near[1] if abs(near[0] - tu) / near[0] < 0.03 else 'unknown OFDM numerology'
            need = next((w for k, w in OFDM_MIN_BW.items() if name.startswith(k)), 0)
            if bw < 0.7 * need:
                return {'label': 'ofdm', 'confidence': 0.4,
                        'summary': f"OFDM-like, Tu {tu:.1f} us as in {name}, but only {bw/1e3:.0f} kHz wide: a part of such a signal or something else",
                        'evidence': ev + [f"cyclic-prefix correlation x{ratio:.0f} at {tu:.1f} us; {name} is at least {need/1e6:g} MHz wide"]}
            return {'label': 'ofdm', 'confidence': 0.85 if name != 'unknown OFDM numerology' else 0.6,
                    'summary': f"OFDM, Tu {tu:.1f} us -> {name}", 'evidence': ev + [f"cyclic-prefix correlation x{ratio:.0f} at {tu:.1f} us"]}
        bp = F.get('burst_period_ms')
        if bp and abs(bp - 102.4) < 3:
            return {'label': 'wideband', 'confidence': 0.7, 'summary': 'bursts every 102.4 ms: Wi-Fi beacon period (often 2.4 GHz Wi-Fi leaking into the receiver)',
                    'evidence': ev + [f"burst period {bp} ms"]}
        return {'label': 'wideband', 'confidence': 0.4, 'summary': 'wideband signal, no OFDM/FM signature found', 'evidence': ev}

    # 3. carriers
    carrier = bw10 and bw10 < 300 and (bw < 1000 or F.get('line_fraction', 0) > 0.7)
    if carrier and exc < 0.3 and not (F.get('env_voice_ratio', 0) > 10 and exc > 0.08):
        flicker = F.get('burst_ms_median', 1e9) < 20          # sub-20 ms on/off = noise around the threshold
        if duty > 0.9 or flicker:
            return {'label': 'cw', 'confidence': 0.85, 'summary': 'unmodulated carrier',
                    'evidence': ev + [f"-10 dB width {bw10:.0f} Hz, {F.get('line_fraction', 0)*100:.0f}% of the power in one line"]}
        return {'label': 'cw_keyed', 'confidence': 0.7, 'summary': 'keyed carrier (Morse / OOK beacon)',
                'evidence': ev + [f"-10 dB width {bw10:.0f} Hz, {F.get('n_bursts', 0)} bursts"]}

    tones = [t[0] for t in F.get('audio_tones', [])]

    # 4. FM audio with data tones
    at = F.get('audio_fsk_tones_hz')
    if at and F.get('audio_fsk_baud_snr', 0) > 8 and F.get('audio_fsk_tone_share', 0) > 0.5 and exc < 0.35:
        f1, f2 = at
        baud = F.get('audio_fsk_baud', 0)
        name = f"{baud:.0f} Bd, tones {f1}/{f2} Hz"
        alt = []
        if abs(f1 - 1200) < 120 and abs(f2 - 1800) < 150:
            alt = ['MPT1327 trunking', 'FFSK telemetry/SCADA (1200/1800 Hz)']
        elif abs(f1 - 1200) < 120 and abs(f2 - 2200) < 150:
            alt = ['AX.25 packet / APRS (Bell 202)']
        elif abs(f1 - 1200) < 120 and abs(f2 - 2400) < 150:
            alt = ['FFSK data modem (1200/2400 Hz, e.g. telemetry, selcall)']
        return {'label': 'audio_fsk', 'confidence': 0.75, 'summary': f"data tones over FM (FFSK/AFSK): {name}",
                'evidence': ev + [f"audio tone histogram peaks {at}, {F['audio_fsk_tone_share']*100:.0f}% of samples near them, "
                                  f"bit-rate line x{F['audio_fsk_baud_snr']:.0f}"], 'alternatives': alt}

    # 5. digital FSK
    if rate and lv >= 2 and exc < 0.35 and F.get('fsk_line_snr', 0) > 8:
        dev = F.get('fsk_shift_hz', 0) / 2
        lvz = F.get('fsk_levels_hz') or []
        mid_small = lv == 3 and abs(sorted(lvz)[1] - (lvz[0] + lvz[-1]) / 2) < 0.15 * (max(lvz) - min(lvz))
        lab = 'fsk4' if lv == 4 or (lv == 3 and not mid_small) else 'fsk2'
        if mid_small:
            ev.append('3 discriminator levels with a centred middle one: 2FSK with Gaussian filtering / ISI')
        lvs = 4 if lab == 'fsk4' else 2
        h = F.get('fsk_mod_index')
        kind = ('GMSK/MSK-like' if h and 0.4 <= h <= 0.6 and lvs == 2 else f'{lvs}FSK')
        alt = _fsk_candidates(lvs, rate, dev, bw)
        s = f"{kind}, {rate:g} {'sym/s' if lvs == 4 else 'Bd'}, shift {F.get('fsk_shift_hz', 0)/1e3:.2f} kHz"
        if h:
            s += f" (h={h:.2f})"
        e = ev + [f"symbol-rate line {F.get('symbol_rate')} Hz (x{F.get('fsk_line_snr')}), {lv} levels at {F.get('fsk_levels_hz')}"]
        if F.get('period_ms') and F.get('period_corr', 0) > 0.5:
            e.append(f"activity period {F['period_ms']} ms (corr {F['period_corr']:.2f})")
        conf = 0.75
        if F.get('symbol_rate_alternatives') or (F.get('symbol_rate_coherence') or 1) < 0.35:
            conf = 0.55
            e.append(f"symbol rate uncertain: grid coherence {F.get('symbol_rate_coherence')}, "
                     f"other candidate rates {F.get('symbol_rate_alternatives', [])}")
        return {'label': lab, 'confidence': conf, 'summary': s, 'evidence': e, 'alternatives': alt}

    # 6. OOK
    if exc > 0.25 and F.get('ook_pulses', 0) > 8 and duty < 0.95:
        man = F.get('ook_manchester_fraction', 0)
        s = f"OOK/ASK, time unit {F['ook_unit_us']:.0f} us"
        if man > 0.9:
            s += f", Manchester-like (only 1T/2T durations) -> ~{F['ook_baud'] / 2:.0f} bit/s"
        else:
            s += f" (~{F['ook_baud']:.0f} Bd if NRZ)"
        return {'label': 'ook', 'confidence': 0.7, 'summary': s,
                'evidence': ev + [f"{F['ook_pulses']} pulses, {F.get('ook_pulses_per_burst')} per burst"],
                'alternatives': ['remote control / sensor / meter (ISM-SRD)']}

    # 7. analog voice
    evr, avr = F.get('env_voice_ratio', 0), F.get('audio_voice_ratio', 0)
    if exc > 0.1 and evr > 10 and evr > 3 * avr:
        return {'label': 'am_voice', 'confidence': 0.7, 'summary': 'AM (voice-band envelope modulation)',
                'evidence': ev + [f"voice-band shape in the envelope (x{evr:.0f}) much stronger than in the FM discriminator (x{avr:.0f})"]}
    if exc < 0.35 and F.get('audio_voice_ratio', 0) > 6 and bw < 30e3:
        ct = F.get('ctcss_snr', 0) > 20
        s = 'analog narrowband FM, voice-band audio' + (f", CTCSS {F['ctcss_hz']:.1f} Hz" if ct else '')
        return {'label': 'nfm_voice', 'confidence': 0.75 if ct else 0.6, 'summary': s,
                'evidence': ev + [f"audio voice ratio x{F['audio_voice_ratio']:.0f}"]}
    if F.get('sq_line_snr', 0) > 15 and exc > 0.2:
        r = F['sq_line_hz']
        s = f"linear modulation (PSK/QAM), symbol line {r:.0f} Hz"
        if abs(r - 18000) < 300:
            s += ' -> TETRA (pi/4-DQPSK 18 ksym/s)'
        return {'label': 'psk_linear', 'confidence': 0.6, 'summary': s, 'evidence': ev + [f"|z|^2 line x{F['sq_line_snr']:.0f}"]}
    if exc < 0.25 and F.get('fm_std_hz', 0) > 0:
        return {'label': 'unknown', 'confidence': 0.3,
                'summary': 'constant-envelope (angle-modulated) signal; no symbol rate, voice or data tones found',
                'evidence': ev + [f"FM deviation ~{F.get('fm_dev_hz', 0):.0f} Hz, audio tones {tones}"]}
    return {'label': 'unknown', 'confidence': 0.2, 'summary': 'no rule matched', 'evidence': ev}
