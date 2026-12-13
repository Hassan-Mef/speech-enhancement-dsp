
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
        boundary="zeros",
        padded=True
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



def calibrate_noise_spectrum(
    speech,
    fs,
    reference_noise_power,
    start_time=5.5,
    end_time=7.2
):
    """
    Calibrate reference noise power using a quiet
    portion of the noisy speech recording.
    """

    # Extract quiet portion
    start = int(start_time * fs)
    end = int(end_time * fs)

    quiet_segment = speech[start:end]

    if len(quiet_segment) < FRAME_LENGTH:
        raise ValueError("Quiet segment is too short!")

    # Calculate STFT using identical parameters
    frequencies, times, Zxx = stft(
        quiet_segment,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        boundary="zeros",
        padded=True
    )

    # Average quiet-segment power spectrum
    quiet_power = np.mean(
        np.abs(Zxx) ** 2,
        axis=1
    )

    # Select reliable frequency bins
    threshold = np.max(reference_noise_power) * 1e-4

    valid = (
        (reference_noise_power > threshold) &
        (frequencies >= 100) &
        (frequencies <= 8000)
    )

    if not np.any(valid):
        raise ValueError("No reliable frequency bins found!")

    # Estimate scalar calibration factor
    ratios = (
        quiet_power[valid] /
        reference_noise_power[valid]
    )

    beta = np.median(ratios)

    # Calibrated noise power spectrum
    calibrated_noise_power = beta * reference_noise_power

    print("\n========== NOISE CALIBRATION ==========")
    print(f"Quiet segment       : {start_time} - {end_time} seconds")
    print(f"Calibration factor  : {beta:.6f}")
    print(f"Valid frequency bins: {np.sum(valid)}")

    return calibrated_noise_power, beta, quiet_power


def plot_calibrated_noise(
    frequencies,
    reference_power,
    calibrated_power,
    quiet_power
):
    """Compare reference, calibrated and quiet noise spectra."""

    plt.figure(figsize=(12, 5))

    plt.plot(
        frequencies,
        10 * np.log10(reference_power + 1e-15),
        label="Original Noise Reference"
    )

    plt.plot(
        frequencies,
        10 * np.log10(calibrated_power + 1e-15),
        label="Calibrated Noise Estimate"
    )

    plt.plot(
        frequencies,
        10 * np.log10(quiet_power + 1e-15),
        label="Quiet Speech Segment",
        alpha=0.7
    )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power (dB)")
    plt.title("Noise Spectrum Calibration")

    plt.xlim(0, 10000)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "noise_calibration.png",
        dpi=150
    )
