
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import periodogram, spectrogram
from pathlib import Path


# Resolve project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "results" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def plot_waveform(audio, fs, title, filename):
    """Plot the audio signal in the time domain."""

    time = np.arange(len(audio)) / fs

    plt.figure(figsize=(12, 4))
    plt.plot(time, audio, linewidth=0.6)

    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    


def plot_frequency_spectrum(audio, fs, title, filename):
    """Calculate and plot the Power Spectral Density."""

    frequencies, power = periodogram(
        audio,
        fs=fs,
        window="hann",
        scaling="density"
    )

    power_db = 10 * np.log10(power + 1e-15)

    plt.figure(figsize=(12, 4))
    plt.plot(frequencies, power_db, linewidth=0.8)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB/Hz)")
    plt.title(title)

    plt.xlim(0, fs / 2)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    


def plot_spectrogram(audio, fs, title, filename):
    """Generate a time-frequency representation."""

    frequencies, times, power = spectrogram(
        audio,
        fs=fs,
        window="hann",
        nperseg=1024,
        noverlap=768,
        scaling="density",
        mode="psd"
    )

    power_db = 10 * np.log10(power + 1e-15)

    plt.figure(figsize=(12, 5))

    plt.pcolormesh(
        times,
        frequencies,
        power_db,
        shading="auto",
        cmap="inferno"
    )

    plt.colorbar(label="Power/Frequency (dB/Hz)")

    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.title(title)

    plt.ylim(0, 10000)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    
