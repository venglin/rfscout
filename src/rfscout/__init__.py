"""rfscout: scan the radio spectrum with a HackRF One and identify what is on the air.

Library entry points:
    rfscout.iq.open_iq(path)                 open a recording (SigMF-style sidecar or explicit params)
    rfscout.scan.scan(iqfile)                detect + flag + identify every signal in a recording
    rfscout.scan.identify_channel(z, fs)     features + protocol search + classification of one signal
    rfscout.features.analyze(z, fs)          feature dict only
"""
__version__ = '0.1.0'
