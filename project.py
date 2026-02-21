import numpy as np
import wave
import matplotlib.pyplot as plt
from pathlib import Path

###############################################################################
# 1) Load Audio Files and Extract Discrete Signals
###############################################################################
def get_discrete_signal(file_path, resample_rate=None):
    """
    Loads a .wav file and returns a discrete signal, its time values, 
    and the original sampling rate.
    """
    with wave.open(file_path, 'r') as wav_file:
        original_sample_rate = wav_file.getframerate()
        n_frames = wav_file.getnframes()
        duration = n_frames / original_sample_rate
        n_channels = wav_file.getnchannels()

        raw_data = wav_file.readframes(n_frames)
        signal = np.frombuffer(raw_data, dtype=np.int16)

        # If stereo, take just one channel
        if n_channels > 1:
            signal = signal[::n_channels]

        # Create time array
        time_values = np.linspace(0, duration, len(signal), endpoint=False)

        # Resample if needed
        if resample_rate and resample_rate != original_sample_rate:
            from scipy.signal import resample
            num_samples = int(duration * resample_rate)
            signal = resample(signal, num_samples)
            time_values = np.linspace(0, duration, len(signal), endpoint=False)

    return signal, time_values, original_sample_rate

###############################################################################
# 2) Filter Signals in the Frequency Domain
###############################################################################
def filter_signal_frequency_domain(signal, sample_rate, low_freq=50, high_freq=5000):
    """
    Filters the signal in frequency domain by zeroing out frequency 
    components outside the [low_freq, high_freq] range.
    """
    N = len(signal)
    
    # Use FFT for DFT
    X = np.fft.fft(signal)
    
    # Frequency resolution
    freqs = np.fft.fftfreq(N, d=1/sample_rate)
    
    # Apply frequency filtering
    X[(freqs < low_freq) | (freqs > high_freq)] = 0
    
    # Use IFFT for IDFT
    filtered_signal = np.fft.ifft(X)
    
    # Return real part (original signal assumed real)
    return np.real(filtered_signal)

###############################################################################
# 3) Compute Signal Energy
###############################################################################
def compute_energy(signal):
    """
    Compute the energy of a given signal.
    """
    return np.sum(np.abs(signal)**2)

###############################################################################
# 4) Classify Voice Signals
###############################################################################
def classify_voice(energy_value, avg_energy_male, avg_energy_female):
    """
    Classify a voice signal based on comparing its energy to the 
    average energies of male and female signals.
    """
    diff_male = abs(energy_value - avg_energy_male)
    diff_female = abs(energy_value - avg_energy_female)
    
    return "Male" if diff_male < diff_female else "Female"

###############################################################################
# Main Script (Example Demonstration)
###############################################################################
if __name__ == "__main__":
    sample_dir = Path(__file__).resolve().parent / "samples"

    # Load Reference Audio Files (Male and Female)
    male_file_path = sample_dir / "male.wav"
    female_file_path = sample_dir / "female.wav"
    
    male_signal, male_time, male_sr = get_discrete_signal(male_file_path)
    female_signal, female_time, female_sr = get_discrete_signal(female_file_path)
    
    # Filter Signals (Remove Noise outside 50-5000 Hz)
    male_filtered = filter_signal_frequency_domain(male_signal, male_sr, low_freq=50, high_freq=5000)
    female_filtered = filter_signal_frequency_domain(female_signal, female_sr, low_freq=50, high_freq=5000)
    
    # Compute Energies
    male_energy = compute_energy(male_filtered)
    female_energy = compute_energy(female_filtered)
    
    avg_energy_male = male_energy
    avg_energy_female = female_energy
    
    print(f"Reference Male Energy: {avg_energy_male}")
    print(f"Reference Female Energy: {avg_energy_female}")
    
    # Classify a New Voice Recording
    new_file_path = sample_dir / "female.wav"
    new_signal, new_time, new_sr = get_discrete_signal(new_file_path)
    
    new_filtered = filter_signal_frequency_domain(new_signal, new_sr, low_freq=50, high_freq=5000)
    new_energy = compute_energy(new_filtered)
    
    result = classify_voice(new_energy, avg_energy_male, avg_energy_female)
    print(f"New Signal Energy: {new_energy}")
    print(f"Classification Result: {result}")
    
    # Visualization (Optional)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))

    axs[0, 0].plot(male_time, male_signal, label="Original Male Signal")
    axs[0, 0].set_title("Original Male Signal")
    axs[0, 0].legend()

    axs[0, 1].plot(male_time, male_filtered, label="Filtered Male Signal", color='r')
    axs[0, 1].set_title("Filtered Male Signal")
    axs[0, 1].legend()

    axs[1, 0].plot(female_time, female_signal, label="Original Female Signal")
    axs[1, 0].set_title("Original Female Signal")
    axs[1, 0].legend()

    axs[1, 1].plot(female_time, female_filtered, label="Filtered Female Signal", color='r')
    axs[1, 1].set_title("Filtered Female Signal")
    axs[1, 1].legend()

    plt.tight_layout()
    plt.show()
