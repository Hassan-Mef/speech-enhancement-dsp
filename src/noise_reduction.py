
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


def save_enhanced_audio(audio, fs):
    """Save the enhanced audio as a WAV file."""

    output_path = OUTPUT_DIR / "enhanced_speech.wav"

    sf.write(
        output_path,
        audio,
        fs,
        subtype="PCM_16"
    )

    print(f"\nEnhanced audio saved: {output_path}")

    return output_path
