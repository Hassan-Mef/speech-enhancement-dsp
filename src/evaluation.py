
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from scipy.signal import stft
from noise_estimation import FRAME_LENGTH, OVERLAP


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "results" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_rms(signal):
    """Calculate RMS amplitude of a signal."""

    return np.sqrt(np.mean(signal ** 2))


def calculate_dbfs(rms):
    """Convert RMS amplitude to dBFS."""

    return 20 * np.log10(rms + 1e-15)


def extract_segment(signal, fs, start_time, end_time):
    """Extract a specific time interval from an audio signal."""

    start = int(start_time * fs)
    end = int(end_time * fs)

    return signal[start:end]



def evaluate_audio(
    original,
    enhanced,
    fs,
    quiet_start=1.0,
    quiet_end=3.8,
    speech_start=5.6,
    speech_end=6.5
):
    """Evaluate noise reduction and speech-level preservation."""

    original_quiet = extract_segment(
        original, fs, quiet_start, quiet_end
    )

    enhanced_quiet = extract_segment(
        enhanced, fs, quiet_start, quiet_end
    )

    original_speech = extract_segment(
        original, fs, speech_start, speech_end
    )

    enhanced_speech = extract_segment(
        enhanced, fs, speech_start, speech_end
    )

    if min(
        len(original_quiet),
        len(enhanced_quiet),
        len(original_speech),
        len(enhanced_speech)
    ) == 0:
        raise ValueError("One or more evaluation segments are empty.")

    original_quiet_db = calculate_dbfs(
        calculate_rms(original_quiet)
    )

    enhanced_quiet_db = calculate_dbfs(
        calculate_rms(enhanced_quiet)
    )

    original_speech_db = calculate_dbfs(
        calculate_rms(original_speech)
    )

    enhanced_speech_db = calculate_dbfs(
        calculate_rms(enhanced_speech)
    )

    noise_reduction = original_quiet_db - enhanced_quiet_db

    speech_level_change = enhanced_speech_db - original_speech_db

    print("\n========== PERFORMANCE EVALUATION ==========")

    print("\n--- Quiet Region (1.0 - 3.8 s) ---")
    print(f"Original RMS level : {original_quiet_db:.2f} dBFS")
    print(f"Enhanced RMS level : {enhanced_quiet_db:.2f} dBFS")
    print(f"Level reduction   : {noise_reduction:.2f} dB")

    print("\n--- Speech Region (5.6 - 6.5 s) ---")
    print(f"Original RMS level : {original_speech_db:.2f} dBFS")
    print(f"Enhanced RMS level : {enhanced_speech_db:.2f} dBFS")
    print(f"Speech level change: {speech_level_change:.2f} dB")

    print("\n============================================")

    return {
        "original_quiet_db": original_quiet_db,
        "enhanced_quiet_db": enhanced_quiet_db,
        "noise_reduction_db": noise_reduction,
        "original_speech_db": original_speech_db,
        "enhanced_speech_db": enhanced_speech_db,
        "speech_level_change_db": speech_level_change
    }

def plot_waveform_comparison(original, enhanced, fs):
    """Compare original and enhanced audio waveforms."""

    time = np.arange(len(original)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(13, 7))

    axes[0].plot(time, original, linewidth=0.5)
    axes[0].set_title("Original Noisy Speech")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)

    axes[1].plot(time, enhanced, linewidth=0.5)
    axes[1].set_title("Enhanced Speech")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "waveform_comparison.png",
        dpi=150
    )





def plot_frequency_validation(
    original,
    enhanced,
    fs,
    calibrated_noise_power,
    start_time=1.0,
    end_time=3.8
):
    """Compare original and enhanced quiet-region spectra."""

    # Extract identical quiet segments
    original_quiet = extract_segment(
        original, fs, start_time, end_time
    )

    enhanced_quiet = extract_segment(
        enhanced, fs, start_time, end_time
    )

    # Calculate STFT using identical settings
    frequencies, _, original_stft = stft(
        original_quiet,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        boundary="zeros",
        padded=True
    )

    _, _, enhanced_stft = stft(
        enhanced_quiet,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        boundary="zeros",
        padded=True
    )

    # Calculate average power spectra
    original_power = np.mean(
        np.abs(original_stft) ** 2,
        axis=1
    )

    enhanced_power = np.mean(
        np.abs(enhanced_stft) ** 2,
        axis=1
    )

    # Convert to dB
    original_db = 10 * np.log10(original_power + 1e-15)
    enhanced_db = 10 * np.log10(enhanced_power + 1e-15)

    noise_db = 10 * np.log10(
        calibrated_noise_power + 1e-15
    )

    # Difference in dB
    suppression_db = original_db - enhanced_db

    # Plot comparison
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))

    axes[0].plot(
        frequencies,
        original_db,
        label="Original Quiet Speech"
    )

    axes[0].plot(
        frequencies,
        enhanced_db,
        label="Enhanced Quiet Speech"
    )

    axes[0].plot(
        frequencies,
        noise_db,
        label="Calibrated Noise Reference",
        alpha=0.8
    )

    axes[0].set_title("Frequency-Domain Comparison")
    axes[0].set_ylabel("Power (dB)")
    axes[0].set_xlim(0, 10000)
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(
        frequencies,
        suppression_db
    )

    axes[1].axhline(0, linestyle="--", linewidth=1)

    axes[1].set_title("Frequency-Dependent Suppression")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Reduction (dB)")
    axes[1].set_xlim(0, 10000)
    axes[1].grid(True)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "frequency_validation.png",
        dpi=150
    )

    return frequencies, suppression_db

 