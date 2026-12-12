"""Receiver selection: one object that hides whether a HackRF One or a UHD device (Ettus USRP
B200/B210 and clones) does the receiving.

``Radio`` carries the device kind and its gain settings and offers the operations the live
commands need: ``capture`` (IQ file), ``stream`` (continuous chunks), ``sweep_lines`` (rows in
hackrf_sweep shape), ``info`` and ``write_meta``. Recordings are cs8 for the HackRF and cs16 for
UHD devices (12-bit ADC), each with a SigMF sidecar that names the hardware and its clock grid.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace

from . import iq

DEVICES = ('hackrf', 'uhd')
ALIASES = {'hackrf': 'hackrf', 'hackrf_one': 'hackrf', 'uhd': 'uhd', 'usrp': 'uhd', 'b200': 'uhd', 'b210': 'uhd',
           'b205': 'uhd', 'b200mini': 'uhd', 'b205mini': 'uhd'}
HACKRF_GRID_HZ = 2.5e6          # HackRF: harmonics of its 10 MHz reference land on a 2.5 MHz grid
UHD_REF_HZ = 40e6               # B200/B210 reference oscillator


def device_name(s: str | None) -> str:
    s = (s or os.environ.get('RFSCOUT_DEVICE') or 'hackrf').strip().lower()
    if s not in ALIASES:
        raise ValueError(f"unknown device '{s}' (use one of: {', '.join(sorted(ALIASES))})")
    return ALIASES[s]


@dataclass
class Radio:
    device: str = 'hackrf'
    lna: int = 32                # HackRF IF gain
    vga: int = 30                # HackRF baseband gain
    amp: bool = False            # HackRF RF amplifier
    gain: float | None = None    # UHD overall RX gain (default uhd.DEFAULT_GAIN)
    args: str = ''               # UHD device args, e.g. "serial=<serial>" or "type=b200"
    antenna: str = 'RX2'         # UHD RX antenna port
    ppm: float = 0.0             # known reference error to correct (ppm; negative = clock slow)
    pps_cal: float = 0.0         # UHD: measure the error from the PPS input for this many seconds first
    cal: dict = field(default_factory=dict, repr=False, compare=False)   # correction actually in use

    def __post_init__(self):
        self.device = device_name(self.device)
        if self.pps_cal and not self.is_uhd:
            raise ValueError('--pps-cal needs a UHD device with a PPS input (--device uhd)')

    @classmethod
    def from_args(cls, a) -> 'Radio':
        """Build from parsed CLI arguments (missing attributes keep their defaults)."""
        g = lambda k, d: getattr(a, k, d) if getattr(a, k, None) is not None else d
        return cls(device=device_name(getattr(a, 'device', None)), lna=g('lna', 32), vga=g('vga', 30),
                   amp=bool(g('amp', False)), gain=getattr(a, 'gain', None), args=g('uhd_args', ''),
                   antenna=g('antenna', 'RX2'), ppm=float(g('ppm', 0.0)), pps_cal=float(g('pps_cal', 0.0)))

    # -- properties
    @property
    def is_uhd(self) -> bool:
        return self.device == 'uhd'

    @property
    def fmt(self) -> str:
        return 'cs16' if self.is_uhd else 'cs8'

    @property
    def ext(self) -> str:
        return '.' + self.fmt

    @property
    def hw(self) -> str:
        return 'USRP (UHD)' if self.is_uhd else 'HackRF One'

    @property
    def uhd_gain(self) -> float:
        from . import uhd
        return uhd.DEFAULT_GAIN if self.gain is None else float(self.gain)

    def clock_grid(self, fs: float | None = None) -> list[float]:
        """Spacings of the receiver's own clock harmonics (lines that do not move when retuned)."""
        if not self.is_uhd:
            return [HACKRF_GRID_HZ]
        from . import uhd
        mcr = uhd.master_clock(fs) if fs else UHD_REF_HZ
        return sorted({UHD_REF_HZ, float(mcr)})

    def settings(self) -> dict:
        """Gain and frequency-correction settings for JSON results and metadata."""
        if self.is_uhd:
            d = {'device': 'uhd', 'gain': self.uhd_gain, 'antenna': self.antenna}
            if self.args:
                d['uhd_args'] = self.args
        else:
            d = {'device': 'hackrf', 'lna': self.lna, 'vga': self.vga, 'amp': self.amp}
        src = self.cal.get('source') or ('manual' if self.ppm else 'pps pending' if self.pps_cal else None)
        if src and src != 'none':
            d['ppm'] = self.cal.get('ppm', self.ppm)
            d['ppm_source'] = src
            if 'ppm_err' in self.cal:
                d['ppm_err'] = self.cal['ppm_err']
        return d

    def _correction(self) -> tuple:
        """(ppm, pps_cal seconds, dict to fill): a PPS measurement is made once and then reused."""
        if self.pps_cal and self.cal.get('source') == 'pps':
            return self.cal['ppm'], 0.0, None
        return self.ppm, self.pps_cal, self.cal

    def _hackrf_fc(self, fc: float) -> float:
        if self.ppm:
            self.cal.update(ppm=self.ppm, source='manual')
        return fc / (1 + self.ppm * 1e-6)

    def less_gain(self, step: float) -> 'Radio':
        """Same receiver with ``step`` dB less gain (intermodulation test)."""
        if self.is_uhd:
            return replace(self, gain=max(0.0, self.uhd_gain - step))
        return replace(self, lna=max(0, self.lna - int(step)))

    def gain_step(self) -> float:
        return 8.0

    # -- operations
    def backend(self):
        if self.is_uhd:
            from . import uhd
            return uhd
        from . import hackrf
        return hackrf

    def info(self) -> dict:
        return self.backend().info(self.args) if self.is_uhd else self.backend().info()

    def keep_awake(self, on: bool = True) -> None:
        from . import hackrf
        hackrf.keep_awake(on)

    def capture(self, path: str, fc: float, fs: float, seconds: float) -> dict:
        b = self.backend()
        if self.is_uhd:
            ppm, pps, cal = self._correction()
            cap = b.capture(path, fc, fs, seconds, self.uhd_gain, self.args, self.antenna, ppm=ppm, pps_cal=pps, cal=cal)
        else:
            cap = b.capture(path, self._hackrf_fc(fc), fs, seconds, self.lna, self.vga, self.amp)
            cap['fc'] = fc
            cap.pop('correction', None)
        cap.update(self.settings())
        cap['format'] = self.fmt
        return cap

    def write_meta(self, path: str, fs: float, fc: float, start_unix: float | None = None, **extra) -> str:
        return iq.write_meta(path, fs, fc, self.fmt, start_unix, hw=self.hw, clock_grid_hz=self.clock_grid(fs),
                             **self.settings(), **extra)

    def stream(self, fc: float, fs: float, chunk: int, seconds: float | None = None, log=None):
        b = self.backend()
        if self.is_uhd:
            ppm, pps, cal = self._correction()
            return b.Stream(fc, fs, chunk, seconds, self.uhd_gain, self.args, self.antenna, log=log, ppm=ppm,
                            pps_cal=pps, cal=cal)
        return b.Stream(self._hackrf_fc(fc), fs, chunk, seconds, self.lna, self.vga, self.amp, log=log)

    def sweep_lines(self, f_lo_mhz: float, f_hi_mhz: float, bin_hz: float, fs: float | None = None):
        b = self.backend()
        if self.is_uhd:
            ppm, pps, cal = self._correction()
            return b.sweep_lines(f_lo_mhz, f_hi_mhz, bin_hz, self.uhd_gain, self.args, self.antenna,
                                 fs=fs or b.SWEEP_RATE, ppm=ppm, pps_cal=pps, cal=cal)
        if self.ppm:
            raise ValueError('hackrf_sweep cannot apply a ppm correction; use --device uhd or drop --ppm')
        return b.sweep_lines(int(f_lo_mhz), int(math.ceil(f_hi_mhz)), bin_hz, self.lna, self.vga, self.amp)
