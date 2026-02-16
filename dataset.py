import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
import matplotlib.pyplot as plt

def generate_spectrogram(audio_path, output_path):
    # Parameters exactly as per your original code
    sample_rate, audio_data = wavfile.read(audio_path)
    nperseg = 256
    noverlap = 128
    
    plt.figure(figsize=(5, 5))
    plt.specgram(audio_data, Fs=sample_rate, NFFT=nperseg, noverlap=noverlap, cmap='viridis')
    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()

# Note: CSV Loading logic from unsegmented.xlsx/csv also goes here