
from pathlib import Path

from audio_loader import load_audio, get_audio_info

from evaluation import plot_frequency_validation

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


from evaluation import (
    evaluate_audio,
    plot_waveform_comparison
)


from noise_reduction import diagnose_quiet_region



# ==========================================
# DATASET SELECTION
# ==========================================

DATASET = 2

if DATASET == 1:
    speech_file = "noisy_speech.wav"
    noise_file = "noise_reference.wav"

elif DATASET == 2:
    speech_file = "noisy_speech_2.wav"
    noise_file = "noise_reference_2.wav"

else:
    raise ValueError("Invalid dataset selection")


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "audio" / "original"


# ==========================================
# STEP 1: AUDIO ACQUISITION
# ==========================================

speech, fs_speech = load_audio(
    AUDIO_DIR / speech_file
)

noise, fs_noise = load_audio(
    AUDIO_DIR / noise_file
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
    start_time=1.0,
    end_time=3.8
)

plot_calibrated_noise(
    noise_frequencies,
    noise_power,
    calibrated_noise_power,
    quiet_power
)

print("\nNoise calibration completed.")



diagnose_quiet_region(
    speech,
    fs_speech,
    calibrated_noise_power,
    alpha=1.0,
    floor_ratio=0.02,
    start_time=1.0,
    end_time=3.8
)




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



# ==========================================
# STEP 9: PERFORMANCE EVALUATION
# ==========================================

print("\nEvaluating noise reduction performance...")

metrics = evaluate_audio(
    speech,
    enhanced_speech,
    fs_speech
)

plot_waveform_comparison(
    speech,
    enhanced_speech,
    fs_speech
)

print("\nPerformance evaluation completed!")




# ==========================================
# STEP 10: SUPPRESSION FACTOR EXPERIMENTS
# ==========================================

alpha_values = [0.8, 1.0, 1.5, 2.0, 2.5]

experiment_results = {}

for alpha in alpha_values:

    print(f"\nRunning experiment: alpha = {alpha}")

    enhanced = spectral_subtraction(
        speech,
        fs_speech,
        calibrated_noise_power,
        alpha=alpha,
        floor_ratio=0.02
    )

    filename = f"enhanced_alpha_{alpha:.1f}.wav"

    save_enhanced_audio(
        enhanced,
        fs_speech,
        filename
    )

    metrics = evaluate_audio(
        speech,
        enhanced,
        fs_speech
    )

    experiment_results[alpha] = metrics

    print(f"Experiment alpha={alpha} completed.")


# ==========================================
# STEP 11: EXPERIMENT SUMMARY
# ==========================================

print("\n========== EXPERIMENT COMPARISON ==========")

print("Alpha | Noise Reduction | Speech Change")

for alpha, metrics in experiment_results.items():

    print(
        f"{alpha:4.1f} | "
        f"{metrics['noise_reduction_db']:8.2f} dB | "
        f"{metrics['speech_level_change_db']:8.2f} dB"
    )

print("\nAll experiments completed!")



# ==========================================
# STEP 12: FINAL ENHANCED AUDIO
# ==========================================

print("\nGenerating final enhanced audio...")

FINAL_ALPHA = 2.5

final_enhanced = spectral_subtraction(
    speech,
    fs_speech,
    calibrated_noise_power,
    alpha=FINAL_ALPHA,
    floor_ratio=0.02
)

final_output_path = save_enhanced_audio(
    final_enhanced,
    fs_speech,
    "final_enhanced_speech.wav"
)

print("\nFinal enhanced audio saved:", final_output_path)

# Evaluate final output
final_metrics = evaluate_audio(
    speech,
    final_enhanced,
    fs_speech
)

# Generate final original vs enhanced waveform comparison
plot_waveform_comparison(
    speech,
    final_enhanced,
    fs_speech
)

print("\nFinal waveform comparison generated!")


# ==========================================
# STEP 13: FINAL FREQUENCY VALIDATION
# ==========================================

print("\nGenerating final frequency-domain comparison...")

frequencies, suppression = plot_frequency_validation(
    speech,
    final_enhanced,
    fs_speech,
    calibrated_noise_power,
    start_time=1.0,
    end_time=3.8
)

print("Final frequency-domain validation completed!")

plt.show()