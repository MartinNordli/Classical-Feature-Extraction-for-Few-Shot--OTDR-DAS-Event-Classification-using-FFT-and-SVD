import numpy as np
import matplotlib.pyplot as plt

# Generer syntetiske romlig-temporale data (12 kanaler, 1000 tidssteg)
n_channels = 12
n_time = 1000
time = np.linspace(0, 10, n_time)
channels = np.arange(n_channels)
T, C = np.meshgrid(time, channels)

# Simuler en lokal vibrasjon (f.eks. risting på kanal 4 og 5 med 5 Hz)
vibration = np.sin(2 * np.pi * 5 * T) * np.exp(-(T - 5)**2)
mask = (C == 4) | (C == 5)
data = np.random.randn(n_channels, n_time) * 0.5  # Bakgrunnsstøy
data[mask] += vibration[mask] * 3

# 1. Utfør 2D FFT for å se frekvenskomponentene
fft_2d = np.abs(np.fft.fftshift(np.fft.fft2(data)))

# 2. Utfør SVD for å dekomponere signalet
U, S, Vt = np.linalg.svd(data, full_matrices=False)

# Rekonstruer signalet ved å kun beholde de to viktigste modusene
S_reduced = np.zeros_like(S)
S_reduced[:2] = S[:2]
data_reduced = U @ np.diag(S_reduced) @ Vt

# Visualisering av prosessen
fig, axes = plt.subplots(3, 1, figsize=(10, 8))

im0 = axes[0].imshow(data, aspect='auto', cmap='viridis')
axes[0].set_title('Originale Rom-Tid Data (Med støy)')
axes[0].set_ylabel('Kanal')

im1 = axes[1].imshow(fft_2d, aspect='auto', cmap='magma')
axes[1].set_title('2D FFT Spektrum (Romfrekvens vs Tidsfrekvens)')
axes[1].set_ylabel('Romfrekvens')

im2 = axes[2].imshow(data_reduced, aspect='auto', cmap='viridis')
axes[2].set_title('SVD-filtrert signal (Kun de 2 mest energirike modusene)')
axes[2].set_ylabel('Kanal')
axes[2].set_xlabel('Tidssampling')

plt.tight_layout()
plt.show()