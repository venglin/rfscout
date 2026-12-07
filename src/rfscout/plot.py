"""Optional matplotlib output (pip install rfscout[plot])."""
from __future__ import annotations

import numpy as np


def scan_png(res: dict, path: str, fmin: float | None = None, fmax: float | None = None) -> str:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P, f, frame_s, floor = res['_spectrum']
    m = np.ones(len(f), bool)
    if fmin is not None:
        m &= f >= fmin
    if fmax is not None:
        m &= f <= fmax
    mean = 10 * np.log10(np.mean(10 ** (P / 10), 0))
    fig, ax = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw=dict(height_ratios=[1.2, 2.5]), sharex=True)
    fm = f[m] / 1e6
    ax[0].plot(fm, P.max(0)[m], lw=.5, label='max hold', color='#c44')
    ax[0].plot(fm, mean[m], lw=.6, label='mean', color='#246')
    ax[0].plot(fm, floor[m], lw=.6, label='floor', color='#999')
    for s in res['signals']:
        if not (fm[0] <= s['f_hz'] / 1e6 <= fm[-1]):
            continue
        lab = s['classification']['label']
        ax[0].axvspan((s['f_hz'] - s['bw_hz'] / 2) / 1e6, (s['f_hz'] + s['bw_hz'] / 2) / 1e6, color='orange', alpha=.25)
        ax[0].annotate(lab, (s['f_hz'] / 1e6, floor[m].min()), rotation=90, fontsize=7, va='bottom', ha='center')
    ax[0].legend(loc='upper right', fontsize=8)
    ax[0].set_ylabel('dB')
    ax[0].set_title(f"{res['file']}  fc {res['fc_hz']/1e6:.4f} MHz  fs {res['fs_hz']/1e6:.3f} Msps  RBW {res['rbw_hz']:.0f} Hz")
    v = np.percentile(P[:, m], [20, 99.7])
    ax[1].imshow(P[:, m], aspect='auto', origin='lower', cmap='viridis', vmin=v[0], vmax=v[1],
                 extent=[fm[0], fm[-1], res['skip_s'], res['skip_s'] + P.shape[0] * frame_s])
    ax[1].set_xlabel('MHz')
    ax[1].set_ylabel('s')
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path
