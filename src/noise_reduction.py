
import numpy as np
import soundfile as sf

from scipy.signal import stft, istft
from pathlib import Path

from noise_estimation import FRAME_LENGTH, OVERLAP


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "audio" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def spectral_subtraction(
    speech,
    fs,
    calibrated_noise_power,
    alpha=1.0,
    floor_ratio=0.02
):
    """
    Perform power spectral subtraction on noisy speech.

    Parameters:
        speech: Noisy speech signal
        fs: Sampling frequency
        calibrated_noise_power: Estimated noise power spectrum
        alpha: Noise suppression factor
        floor_ratio: Minimum retained power relative to noisy power

    Returns:
        Enhanced speech signal
    """

    # --------------------------------------
    # STEP 1: Calculate STFT of noisy speech
    # --------------------------------------

    frequencies, times, Zxx = stft(
        speech,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        boundary="zeros",
        padded=True
    )

    # --------------------------------------
    # STEP 2: Calculate noisy speech power
    # --------------------------------------

    noisy_power = np.abs(Zxx) ** 2


    # ======================================
    # DIAGNOSTIC: NOISE CONTRIBUTION
    # ======================================
    
    noise_contribution = (
        alpha * calibrated_noise_power[:, np.newaxis]
    )
    
    noise_ratio = noise_contribution / (
        noisy_power + 1e-15
    )
    
    valid_bins = noisy_power > (
        np.max(noisy_power) * 1e-8
    )
    
    print("\n========== SUBTRACTION DIAGNOSTICS ==========")
    
    print(
        "Median noise-to-signal power ratio:",
        f"{np.median(noise_ratio[valid_bins]):.4f}"
    )
    
    print(
        "90th percentile noise ratio:",
        f"{np.percentile(noise_ratio[valid_bins], 90):.4f}"
    )
    
    print(
        "Percentage of bins reaching spectral floor:",
        f"{100 * np.mean((noisy_power - noise_contribution <= floor_ratio * noisy_power)[valid_bins]):.2f}%"
    )
    
    print("=============================================")
    

    # Ensure noise spectrum has correct dimensions
    if len(calibrated_noise_power) != noisy_power.shape[0]:
        raise ValueError("Noise and speech frequency bins do not match!")

    # --------------------------------------
    # STEP 3: Spectral subtraction
    # --------------------------------------

    subtracted_power = (
        noisy_power -
        alpha * calibrated_noise_power[:, np.newaxis]
    )

    # --------------------------------------
    # STEP 4: Apply spectral floor
    # --------------------------------------

    minimum_power = floor_ratio * noisy_power

    enhanced_power = np.maximum(
        subtracted_power,
        minimum_power
    )

    # --------------------------------------
    # STEP 5: Recover enhanced magnitude
    # --------------------------------------

    enhanced_magnitude = np.sqrt(enhanced_power)

    # Preserve original noisy speech phase
    phase = Zxx / (np.abs(Zxx) + 1e-15)

    enhanced_spectrum = (
        enhanced_magnitude * phase
    )

    # --------------------------------------
    # STEP 6: Inverse STFT
    # --------------------------------------

    _, enhanced_speech = istft(
        enhanced_spectrum,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        input_onesided=True,
        boundary=True
    )

    # Ensure output has the same number of samples
    if len(enhanced_speech) > len(speech):
        enhanced_speech = enhanced_speech[:len(speech)]

    elif len(enhanced_speech) < len(speech):
        enhanced_speech = np.pad(
            enhanced_speech,
            (0, len(speech) - len(enhanced_speech))
        )

    print("\n========== SPECTRAL SUBTRACTION ==========")
    print(f"Frame length       : {FRAME_LENGTH}")
    print(f"Overlap            : {OVERLAP}")
    print(f"Suppression factor : {alpha}")
    print(f"Spectral floor     : {floor_ratio * 100:.1f}%")
    print(f"Input samples      : {len(speech)}")
    print(f"Output samples     : {len(enhanced_speech)}")

    return enhanced_speech


def save_enhanced_audio(audio, fs, filename="enhanced_speech.wav"):

    output_path = OUTPUT_DIR / filename

    sf.write(
        output_path,
        audio,
        fs,
        subtype="PCM_16"
    )

    print(f"Enhanced audio saved: {output_path}")

    return output_path




def diagnose_quiet_region(
    speech,
    fs,
    calibrated_noise_power,
    alpha=1.0,
    floor_ratio=0.02,
    start_time=5.5,
    end_time=7.2
):
    """Analyze noise subtraction specifically in a quiet region."""

    quiet = speech[
        int(start_time * fs):int(end_time * fs)
    ]

    frequencies, times, Zxx = stft(
        quiet,
        fs=fs,
        window="hann",
        nperseg=FRAME_LENGTH,
        noverlap=OVERLAP,
        boundary="zeros",
        padded=True
    )

    quiet_power = np.mean(
        np.abs(Zxx) ** 2,
        axis=1
    )

    noise_power = calibrated_noise_power

    # Restrict analysis to reliable frequencies
    valid = (
        (frequencies >= 100) &
        (frequencies <= 8000) &
        (quiet_power > np.max(quiet_power) * 1e-6)
    )

    # Predicted power after subtraction
    predicted_power = np.maximum(
        quiet_power - alpha * noise_power,
        floor_ratio * quiet_power
    )

    # Energy-weighted predicted reduction
    original_energy = np.sum(quiet_power[valid])
    predicted_energy = np.sum(predicted_power[valid])

    predicted_reduction = 10 * np.log10(
        (original_energy + 1e-15) /
        (predicted_energy + 1e-15)
    )

    ratio = (
        noise_power[valid] /
        (quiet_power[valid] + 1e-15)
    )

    floor_percentage = 100 * np.mean(
        predicted_power[valid] <=
        floor_ratio * quiet_power[valid] * 1.000001
    )

    print("\n======= QUIET REGION DIAGNOSTICS =======")

    print(f"Frequency bins analyzed : {np.sum(valid)}")

    print(
        f"Median noise/quiet ratio: "
        f"{np.median(ratio):.4f}"
    )

    print(
        f"Total estimated noise/quiet power ratio: "
        f"{np.sum(noise_power[valid]) / (original_energy + 1e-15):.4f}"
    )

    print(
        f"Bins reaching floor     : "
        f"{floor_percentage:.2f}%"
    )

    print(
        f"Predicted noise reduction: "
        f"{predicted_reduction:.2f} dB"
    )

    print("========================================")

    return predicted_reduction
