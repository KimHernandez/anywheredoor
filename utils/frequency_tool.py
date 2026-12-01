from __future__ import  absolute_import
from __future__ import  division

import torchvision.transforms.functional as F
from data.dataset import inverse_normalize, pytorch_normalize
from utils import array_tool as at
from data import util
import numpy as np
import torch
from PIL import Image
import io

from data.dataset import resize_image
from utils.config import config

def compute_fft(img):
    """
    Apply Fast Fourier Transform (FFT) to the input image.

    Args:
        img (~numpy.ndarray): An image in CHW format.

    Returns:
        tuple: A tuple containing the magnitude and phase spectra of the FFT.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert to frequency domain
    fft_img = torch.fft.fft2(img.to(device))

    # Compute magnitude and phase spectra
    magnitude_spectrum = torch.abs(fft_img)
    phase_spectrum = torch.angle(fft_img)

    return magnitude_spectrum, phase_spectrum


def compute_radial_frequency(magnitude_spectrum, phase_spectrum, radii):
    """
    magnitude_spectrum: (B, C, H, W)
    phase_spectrum:     (B, C, H, W)
    """

    _, _, H, W = magnitude_spectrum.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y = torch.fft.fftshift(torch.fft.fftfreq(H, device=device))
    x = torch.fft.fftshift(torch.fft.fftfreq(W, device=device))
    Y, X = torch.meshgrid(y, x, indexing='ij')

    R = torch.sqrt(X.float()**2 + Y.float()**2)

    power = torch.zeros(config.num_bins, device=device)
    phase = torch.zeros(config.num_bins, device=device)

    for i in range(config.num_bins):
        mask = (R >= radii[i]) & (R < radii[i+1])

        if mask.sum() == 0:
            power[i] = float('nan')
            phase[i] = float('nan')
            continue

        # Sum over batch/channel and masked pixels
        power[i] = magnitude_spectrum[..., mask].pow(2).mean()

        # Average absolute phase
        phase[i] = phase_spectrum[..., mask].abs().mean()

    return power, phase


def radial_profile_to_mask(radii, spectrum, H, W, threshold, device):
    """
    Convert a 1D radial profile into a 2D frequency mask.
    """

    y = torch.fft.fftshift(torch.fft.fftfreq(H, device=device))
    x = torch.fft.fftshift(torch.fft.fftfreq(W, device=device))

    Y, X = torch.meshgrid(y, x, indexing='ij')
    R = torch.sqrt(X**2 + Y**2)

    # Find nearest radial bin
    idx = torch.bucketize(R.flatten(), radii)
    idx = idx.clamp(max=len(spectrum)-1)

    spectrum_2d = spectrum[idx].reshape(H, W)

    # Remove frequencies where attenuation > threshold
    if threshold is None:
        mask = (1 - spectrum_2d).float()
        return mask
    
    mask = (spectrum_2d <= threshold).float()
    return mask


def normalize_spectrum(spectrum):
    min_val = spectrum.min()
    max_val = spectrum.max()

    normalized = (spectrum - min_val) / (max_val - min_val + 1e-8)
    return normalized


def generate_uniform_spectral_image(device, size=512, spectral_slope=0.0, channels=3):
    fy = torch.fft.fftfreq(size, device=device)
    fx = torch.fft.rfftfreq(size, device=device)          # (size//2 + 1,)
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")

    R = torch.sqrt(FX**2 + FY**2)
    R[0, 0] = 1.0
    amplitude = R ** (spectral_slope / 2.0)                # (size, size//2+1)

    phase = 2 * torch.pi * torch.rand((channels, size, amplitude.shape[1]), device=device)
    phase[:, 0, 0] = 0.0                                    # DC must be real
    if size % 2 == 0:                                       # Nyquist bins must be real too
        phase[:, size // 2, 0] = 0.0
        phase[:, 0, -1] = 0.0
        phase[:, size // 2, -1] = 0.0

    spectrum = amplitude.unsqueeze(0) * torch.exp(1j * phase)   # (C, size, size//2+1)
    spectrum[:, 0, 0] = 0

    image = torch.fft.irfft2(spectrum, s=(size, size), dim=(-2, -1))   # (C, size, size), guaranteed real

    image = (image - image.mean(dim=(-2, -1), keepdim=True)) / image.std(dim=(-2, -1), keepdim=True)
    return image


def generate_trigger_magnitude(device, H, W, spectral_slope=0.0, structure_strength=0.5):
    fy = torch.fft.fftfreq(H, device=device).unsqueeze(1)
    fx = torch.fft.fftfreq(W, device=device).unsqueeze(0)
    radius = torch.sqrt(fy**2 + fx**2)

    amplitude = torch.zeros_like(radius, device=device)
    low_band = (radius > 0) & (radius <= config.cutoff)
    amplitude[low_band] = radius[low_band] ** (spectral_slope / 2)

    return amplitude


def generate_trigger_image(device, H, W, spectral_slope=0.0, cutoff=0.1, structure_strength=0.5, magnitude=None):
    if magnitude is None:
        amplitude = generate_trigger_magnitude(device, H, W, spectral_slope, cutoff, structure_strength)
    else:
        H, W = magnitude.shape[2], magnitude.shape[3]
        amplitude = magnitude.squeeze(0)

    phase = 2 * torch.pi * torch.rand((3, H, W), device=device)
    phase[:, 0, 0] = 0.0
    if H % 2 == 0:
        phase[:, H // 2, 0] = 0.0
        phase[:, 0, -1] = 0.0
        phase[:, H // 2, -1] = 0.0

    spectrum = amplitude.unsqueeze(0) * torch.exp(1j * phase)
    spectrum[:, 0, 0] = 0

    image = torch.fft.irfft2(spectrum, s=(H, W), dim=(-2, -1))

    image = (image - image.mean(dim=(-2, -1), keepdim=True)) / image.std(dim=(-2, -1), keepdim=True)

    return image
