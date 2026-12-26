"""Per-recording speech features shared with Unity's SpeechFeatures.cs."""

import numpy as np
from scipy.fft import irfft, rfft


FPS = 15
FEATURES = 12
RATE = 16000
WINDOW = np.hanning(1024)
BAND_EDGES = (4, 10, 16, 32, 64, 128, 256, 480)
MIN_LAG, MAX_LAG = 36, 228


def speech_features(samples, rate):
    """Return [time,12] float32 features centered on 1/15-second bins.

    Columns are loudness, its backward difference, zero crossings, periodicity,
    relative log pitch, and seven log spectral energies. No motion input is used.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all() or rate < 1:
        raise ValueError("Expected finite mono audio at a positive sample rate")
    count = (len(samples) * FPS + rate - 1) // rate
    if rate != RATE:
        size = (len(samples) * RATE + rate - 1) // rate
        samples = np.interp(np.arange(size) * rate / RATE, np.arange(len(samples)), samples)
    # Align the last partial bin to the portion of speech that actually exists.
    starts = np.arange(count) * RATE // FPS
    stops = np.minimum((np.arange(count) + 1) * RATE // FPS, len(samples))
    centers = (starts + stops) // 2
    padded = np.pad(samples, len(WINDOW) // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, len(WINDOW))[centers]
    centered = frames - frames.mean(axis=1, keepdims=True, dtype=np.float64)
    db = 10 * np.log10(np.maximum(1e-10, np.mean(centered ** 2, axis=1)))
    ranked = np.sort(db)
    loud = max(-42., ranked[int((count - 1) * .95)], ranked[-1] - 12.)
    floor = max(-62., loud - 30., min(loud - 12., ranked[count // 10] + 4.))
    level = np.clip((db - floor) / (loud + 2. - floor), 0., 1.)
    crossings = np.mean(np.diff(np.signbit(centered), axis=1), axis=1)

    # One tapered spectrum supplies both log-band energies and a circular
    # autocorrelation estimate. The Hann taper suppresses wraparound.
    power = np.abs(rfft(centered * WINDOW, axis=1, workers=1)) ** 2
    correlation = irfft(power, axis=1, workers=1)
    lags = MIN_LAG + correlation[:, MIN_LAG:MAX_LAG + 1].argmax(axis=1)
    periodicity = correlation[np.arange(count), lags] / np.maximum(correlation[:, 0], 1e-10)
    periodicity = np.clip(periodicity, 0., 1.)
    voiced = (level >= .12) & (periodicity >= .30)
    pitch = np.log2(RATE / lags)
    reference = np.median(pitch[voiced]) if voiced.any() else 0.
    result = np.empty((count, FEATURES), dtype=np.float32)
    result[:, 0] = level
    result[:, 1] = np.diff(level, prepend=level[0])
    result[:, 2] = level * crossings
    result[:, 3] = level * periodicity
    result[:, 4] = np.where(voiced, level * np.clip(pitch - reference, -1., 1.), 0.)
    scale = 2. / (len(WINDOW) * np.sum(WINDOW ** 2))
    for index, (lower, upper) in enumerate(zip(BAND_EDGES, BAND_EDGES[1:]), start=5):
        band_db = 10 * np.log10(np.maximum(1e-10, power[:, lower:upper].sum(axis=1) * scale))
        result[:, index] = level * np.clip((band_db - loud + 50.) / 50., 0., 1.)
    return result
