"""
Simulate data and compute TFR for a given set of parameters.
Evaluates the spread in time and frequency of the TFR parameters.

based on based on https://github.com/LucaIemi/Iemi2017_JNeurosci/blob/master/Figure3.m
originally developed by https://www.cell.com/trends/cognitive-sciences/fulltext/S1364-6613(99)01299-1
used also by https://www.pnas.org/doi/10.1073/pnas.1714522114

Author: Giuliano Giari
        giuliano.giari@gmail.com
        github.com/giulianogiari
"""

# %% imports
import matplotlib.pyplot as plt
import numpy as np
from mne.time_frequency import tfr_array_morlet
from sf_plotting import plot_image

# %% Define parameters
# total duration in seconds.
D = 2
# frequency limits in Hz.
FOILIM = [3, 145]
# number of frequencies to simulate.
N_FREQS = 50
# sampling rate, i.e. N points per sec used to represent sine wave.
SRATE = 500

# %% Create sine waves
# duration of the test oscillation within the signal.
TIMELIM = [0, 1]
# frequency of the test oscillations in Hz.
F = np.logspace(*np.log10(FOILIM), num=N_FREQS)
# Phase of the test oscillations. 2 pi radians = 360 degrees
P = 0.25
# sampling period, i.e. for this e.g. points at 2 ms intervals
T = 1 / SRATE
# time vector.
t = np.arange(-D / 2, D / 2, T)
# convert to radians
myphi = 2 * np.pi * P

# create the signal of the different frequencies

# get the indices of where the signal should be
sigpoints = np.where(np.logical_and(t <= TIMELIM[1], t >= TIMELIM[0]))[0]
# create the signal and sum the sines
mysig = np.zeros_like(t)
mysig[sigpoints] = np.sum([np.sin(2 * f * t[sigpoints] * np.pi + myphi) for f in F], 0)
# plt.plot(t, mysig)

# onset of the signal
t_onset = TIMELIM[0]

# %% define parameters for frequency analysis. the same we use in e_timefrequency

# number of cycles, determines frequency resolution;
WIDTH = [3, 5]
width = np.int32(np.round(np.linspace(*WIDTH, N_FREQS)))
# width = [5] * len(F)
# wavelet length at each frequency
lwav = width * (1 / F)

# %% TF computation

tfr = tfr_array_morlet(
    mysig[None, None, :],
    sfreq=SRATE,
    freqs=F,
    n_cycles=width,
    decim=1,
    output="power",
    zero_mean=True,
    use_fft=True,
)

# compute time and frequency resolution of the wavelet
# https://github.com/mne-tools/mne-python/blob/maint/1.6/mne/time_frequency/tfr.py#L187
sigma_f = F / width
sigma_t = width / (2.0 * np.pi * F)


print(
    f"{np.round(np.max(sigma_t) * 1000, 3)} ms is the maximum time that the lowest wavelet (at {np.min(FOILIM)} Hz) spreads in time."
)

print(
    f"{np.round(np.min(sigma_t) * 1000, 3)} ms is the maximum time that the highest wavelet (at {np.max(FOILIM)} Hz) spreads in time."
)

# %% TF Plot

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax, cb = plot_image(tfr[0, 0, :, :], t, F, ax, cmap="Reds")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title("TFR Simulation")
ax.set_ylim(FOILIM)
ax.set_xlim(
    t[np.nonzero(abs(t - (-1)) < 1e-10)[0]], t[np.nonzero(abs(t - 0.5) < 1e-10)[0]]
)
ax.vlines(t_onset, F[0], F[-1], "k", "-")

# Visualize when it is "safe" to interpret something as "prestimulus"
# onset of oscillation - half a wavelet length
# x1 = t[sigpoints[0]] - lwav / 2
# onset - timeresol (i.e. 2 * sigma_t sensu Tallon-Baudry)
x2 = t[sigpoints[0]] - sigma_t
# plot(x1, outfreqs, 'w')
ax.plot(x2 - t_onset, F, "k--", lw=2)

fig.savefig(
    "/mnt/storage/tier2/ROBBOT-extra/Projects/SemanticForaging/derivatives/fig/tfr_simulation.pdf"
)
