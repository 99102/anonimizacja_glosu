import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call


def pitch_shift(y, sr, n_steps):
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def add_noise(y, sigma):
    noise = np.random.normal(0, sigma, len(y))
    noisy = y + noise
    return noisy / np.max(np.abs(noisy))


def change_tempo(y, rate):
    return librosa.effects.time_stretch(y=y, rate=rate)


def formant_shift(in_path, factor):
    sound = parselmouth.Sound(in_path)

    changed = call(
        sound,
        "Change gender",
        75,
        600,
        factor,
        0.0,
        1.0,
        1.0
    )

    return changed.values[0]


def warp(y, p):
    stft = librosa.stft(y)
    mag = np.abs(stft)
    phase = np.angle(stft)

    n_bins, n_frames = mag.shape

    warp = np.linspace(0, 1, n_bins) ** p

    src_bins = warp * (n_bins - 1)
    dst_bins = np.arange(n_bins)

    warped_mag = np.zeros_like(mag)

    for t in range(n_frames):
        warped_mag[:, t] = np.interp(
            dst_bins,
            src_bins,
            mag[:, t],
            left=0.0,
            right=0.0
        )

    warped_stft = warped_mag * np.exp(1j * phase)

    return librosa.istft(warped_stft)