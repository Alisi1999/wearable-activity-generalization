"""Feature extraction for windows returned by inspect_data.load_split."""
import numpy as np


def window_features(signals):
    """Return six channel means followed by six population standard deviations."""
    if signals.ndim != 3 or signals.shape[1:] != (128, 6):
        raise ValueError("Expected signals with shape (windows, 128, 6)")
    means = signals.mean(axis=1, dtype=np.float64)
    deviations = signals.std(axis=1, dtype=np.float64)
    return np.concatenate((means, deviations), axis=1)
