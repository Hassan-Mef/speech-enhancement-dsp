
import numpy as np
import soundfile as sf


def load_audio(file_path):
    """
    Load an audio file and return the audio samples
    and sampling frequency.
    """

    audio, sample_rate = sf.read(file_path)

    # Convert stereo audio to mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    return audio, sample_rate


def get_audio_info(audio, sample_rate):
    """
    Calculate and display basic audio properties.
    """

    num_samples = len(audio)
    duration = num_samples / sample_rate

    peak_amplitude = np.max(np.abs(audio))

    rms = np.sqrt(np.mean(audio ** 2))

    # Convert RMS amplitude into dBFS
    rms_db = 20 * np.log10(max(rms, 1e-12))

    print(f"Sampling Frequency : {sample_rate} Hz")
    print(f"Number of Samples  : {num_samples}")
    print(f"Duration           : {duration:.2f} seconds")
    print(f"Peak Amplitude     : {peak_amplitude:.4f}")
    print(f"RMS Amplitude      : {rms:.6f}")
    print(f"RMS Level          : {rms_db:.2f} dBFS")

    return duration
