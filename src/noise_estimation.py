
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import stft
from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "results" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# STFT parameters
FRAME_LENGTH = 1024
OVERLAP = 768
HOP_LENGTH = FRAME_LENGTH - OVERLAP


def estimate_noise_spectrum(
    noise,
    fs,
    start_time=1.2
):
    """
    Estimate average noise power spectrum
    using Short-Time Fourier Transform.
    """

    # Select stable portion of noise recording
    start_sample = int(start_time * fs)
    noise_segment = noise[start_sample:]

    if len(noise_segment) < FRAME_LENGTH:
        raise ValueError("Noise segment is too short!")

    # Apply STFT
    frequencies, times, Zxx = stft(
        noise_segment,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        boundary=None,
        padded=False
    )

    # Calculate average noise power spectrum
    noise_power = np.mean(
        np.abs(Zxx) ** 2,
        axis=1
    )

    print("\n========== NOISE ESTIMATION ==========")
    print(f"Noise segment duration : {len(noise_segment)/fs:.2f} seconds")
    print(f"Frame length           : {FRAME_LENGTH} samples")
    print(f"Frame duration         : {FRAME_LENGTH/fs*1000:.2f} ms")
    print(f"Overlap                : {OVERLAP} samples")
    print(f"Hop length             : {HOP_LENGTH} samples")
    print(f"Number of frames       : {Zxx.shape[1]}")

    return frequencies, noise_power


def plot_noise_spectrum(
    frequencies,
    noise_power
):
    """Plot the estimated average noise power spectrum."""

    power_db = 10 * np.log10(noise_power + 1e-15)

    plt.figure(figsize=(12, 4))

    plt.plot(
        frequencies,
        power_db,
        linewidth=0.9
    )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power (dB)")
    plt.title("Estimated Average Noise Power Spectrum")

    plt.grid(True)
    plt.xlim(0, frequencies[-1])

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "estimated_noise_spectrum.png",
        dpi=150
    )
