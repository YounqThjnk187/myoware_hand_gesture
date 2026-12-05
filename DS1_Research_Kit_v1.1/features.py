"""Shared DS1 feature code. Input: (..., time, 3) in original dataset units."""
import numpy as np
FEATURES = ['MAV','RMS','STD','WL_per_step','PTP']

def feature_names(channels):
    return [f'ch{c+1}_{f}' for c in channels for f in FEATURES]

def extract(windows, channels):
    x = np.asarray(windows, dtype=np.float64)[..., list(channels)]
    if x.shape[-2] < 2 or not np.isfinite(x).all():
        raise ValueError('Invalid window (too short or nonfinite)')
    f = np.stack([np.mean(np.abs(x),axis=-2), np.sqrt(np.mean(x*x,axis=-2)),
                  np.std(x,axis=-2), np.mean(np.abs(np.diff(x,axis=-2)),axis=-2),
                  np.ptp(x,axis=-2)],axis=-1)
    return f.reshape(*f.shape[:-2], -1)

def windows(trial, length, hop):
    starts = np.arange(0,len(trial)-length+1,hop)
    return trial[starts[:,None]+np.arange(length)], starts
