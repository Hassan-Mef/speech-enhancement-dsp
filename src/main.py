
from pathlib import Path

from audio_loader import load_audio, get_audio_info

from analysis import (
    plot_waveform,
    plot_frequency_spectrum,
    plot_spectrogram
)

from noise_estimation import (
    estimate_noise_spectrum,
    plot_noise_spectrum,
    calibrate_noise_spectrum,
    plot_calibrated_noise
)

from noise_reduction import (
    spectral_subtraction,
    save_enhanced_audio
)


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "audio" / "original"


# ==========================================
# STEP 1: AUDIO ACQUISITION
# ==========================================

speech, fs_speech = load_audio(
    AUDIO_DIR / "noisy_speech.wav"
)

noise, fs_noise = load_audio(
    AUDIO_DIR / "noise_reference.wav"
)

print("\n========== NOISY SPEECH ==========")
get_audio_info(speech, fs_speech)

print("\n========== NOISE REFERENCE ==========")
get_audio_info(noise, fs_noise)

if fs_speech != fs_noise:
    raise ValueError("Sampling frequencies do not match!")

print("\nAudio acquisition completed successfully.")


# ==========================================
# STEP 2: TIME-DOMAIN ANALYSIS
# ==========================================

print("\nGenerating time-domain plots...")

plot_waveform(
    speech,
    fs_speech,
    "Noisy Speech - Time Domain",
    "noisy_speech_waveform.png"
)

plot_waveform(
    noise,
    fs_noise,
    "Noise Reference - Time Domain",
    "noise_reference_waveform.png"
)


# ==========================================
# STEP 3: FREQUENCY-DOMAIN ANALYSIS
# ==========================================

print("\nGenerating frequency spectrum plots...")

plot_frequency_spectrum(
    speech,
    fs_speech,
    "Noisy Speech - Frequency Spectrum",
    "noisy_speech_spectrum.png"
)

plot_frequency_spectrum(
    noise,
    fs_noise,
    "Noise Reference - Frequency Spectrum",
    "noise_reference_spectrum.png"
)


# ==========================================
# STEP 4: TIME-FREQUENCY ANALYSIS
# ==========================================

print("\nGenerating spectrograms...")

plot_spectrogram(
    speech,
    fs_speech,
    "Noisy Speech - Spectrogram",
    "noisy_speech_spectrogram.png"
)

plot_spectrogram(
    noise,
    fs_noise,
    "Noise Reference - Spectrogram",
    "noise_reference_spectrogram.png"
)

print("\nAll signal analysis completed successfully!")


# ==========================================
# DISPLAY ALL FIGURES TOGETHER
# ==========================================

import matplotlib.pyplot as plt

print("\nDisplaying all analysis figures...")

plt.show()




# ==========================================
# STEP 5: NOISE SPECTRUM ESTIMATION
# ==========================================

print("\nEstimating background noise spectrum...")

noise_frequencies, noise_power = estimate_noise_spectrum(
    noise,
    fs_noise,
    start_time=1.2
)

plot_noise_spectrum(
    noise_frequencies,
    noise_power
)

print("\nNoise spectrum estimation completed.")

# Display all generated figures together
import matplotlib.pyplot as plt

plt.show()


# ==========================================
# STEP 6: NOISE CALIBRATION
# ==========================================

print("\nCalibrating noise spectrum...")

calibrated_noise_power, beta, quiet_power = calibrate_noise_spectrum(
    speech,
    fs_speech,
    noise_power,
    start_time=5.5,
    end_time=7.2
)

plot_calibrated_noise(
    noise_frequencies,
    noise_power,
    calibrated_noise_power,
    quiet_power
)

print("\nNoise calibration completed.")




# ==========================================
# STEP 7: SPECTRAL SUBTRACTION
# ==========================================

print("\nStarting spectral subtraction...")

enhanced_speech = spectral_subtraction(
    speech,
    fs_speech,
    calibrated_noise_power,
    alpha=1.0,
    floor_ratio=0.02
)


# ==========================================
# STEP 8: SAVE ENHANCED AUDIO
# ==========================================

print("\nSaving enhanced speech...")

output_path = save_enhanced_audio(
    enhanced_speech,
    fs_speech
)

print("\nNoise reduction completed successfully!")

# Display all generated figures together
import matplotlib.pyplot as plt

plt.show()

