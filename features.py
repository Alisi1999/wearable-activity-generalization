"""Feature extraction for windows returned by inspect_data.load_split."""
import numpy as np


def _validate_signals(signals):
    signals = np.asarray(signals)
    if signals.ndim != 3 or signals.shape[1:] != (128, 6):
        raise ValueError("Expected signals with shape (windows, 128, 6)")
    return signals


def zero_gyroscope(signals):
    """Return a copy with all three gyroscope channels set to zero."""
    transformed = _validate_signals(signals).copy()
    transformed[:, :, 3:6] = 0
    return transformed


def window_features(signals):
    """Return six channel means followed by six population standard deviations."""
    signals = _validate_signals(signals)
    means = signals.mean(axis=1, dtype=np.float64)
    deviations = signals.std(axis=1, dtype=np.float64)
    return np.concatenate((means, deviations), axis=1)
