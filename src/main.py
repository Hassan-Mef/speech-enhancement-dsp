
import os
from audio_loader import load_audio, get_audio_info


# Project audio directory
AUDIO_DIR = "../audio/original"

# Load noisy speech
speech_path = os.path.join(AUDIO_DIR, "noisy_speech.wav")

speech, fs_speech = load_audio(speech_path)

print("\n========== NOISY SPEECH ==========")
speech_duration = get_audio_info(speech, fs_speech)


# Load noise-only reference
noise_path = os.path.join(AUDIO_DIR, "noise_reference.wav")

noise, fs_noise = load_audio(noise_path)

print("\n========== NOISE REFERENCE ==========")
noise_duration = get_audio_info(noise, fs_noise)


# Check sampling rates
if fs_speech != fs_noise:
    raise ValueError("Sampling rates do not match!")

print("\nBoth recordings loaded successfully.")
