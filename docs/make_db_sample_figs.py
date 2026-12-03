"""Exemplary database sample for the slides: one LibriSpeech dev-clean utterance, clean and after the AWGN simulation
(the same noisy copies used in the noise experiments: sal_final_dataset/simulation_runs/dev_clean_full/awgn/).
Writes PNGs (and the audio) to OUT. Usage: python docs/make_db_sample_figs.py OUT_DIR  (env with soundfile, librosa, matplotlib)"""
import os
import re
import sys

import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

UTT = '1272-128104-0014'
ROOT = '/home/cair-domain/Desktop/rahul/projects'
CLEAN = f'{ROOT}/spl-domain/puneeth_fastdata/LibriSpeech/dev-clean/1272/128104/{UTT}.flac'
TRANS = f'{ROOT}/spl-domain/puneeth_fastdata/LibriSpeech/dev-clean/1272/128104/1272-128104.trans.txt'
NOISY = f'{ROOT}/puneeth/sal_final_dataset/simulation_runs/dev_clean_full/awgn/snr_{{}}_db/{UTT}.wav'
TG = f'{ROOT}/puneeth/sal_final_dataset/mfa_output/textgrids/1272/128104/{UTT}.TextGrid'
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
SNRS = [20, 10, 5, 0]
plt.rcParams.update({'font.size': 14, 'font.family': 'DejaVu Sans'})


def tiers(path):
    """{tier name: [(start, end, label)]} from a Praat TextGrid (non-empty intervals only)."""
    out, name = {}, None
    txt = open(path).read()
    for block in re.split(r'item \[\d+\]:', txt)[1:]:
        name = re.search(r'name = "([^"]*)"', block).group(1)
        out[name] = [(float(a), float(b), t) for a, b, t in
                     re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "([^"]*)"', block) if t.strip()]
    return out


def logmel(y, sr):
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=80)
    return librosa.power_to_db(m, ref=1.0)


transcript = next(l.split(' ', 1)[1].strip() for l in open(TRANS) if l.startswith(UTT))
clean, sr = sf.read(CLEAN)
noisy = {s: sf.read(NOISY.format(s))[0] for s in SNRS}
tg = tiers(TG)
words = tg['words']
phones = [(a, b, re.sub(r'\d', '', l)) for a, b, l in tg['phones']]   # 39-phone set: stress digits removed
dur = len(clean) / sr
t = np.arange(len(clean)) / sr
YLIM = 1.05 * max(np.abs(clean).max(), *(np.abs(y).max() for y in noisy.values()))  # one waveform scale, nothing clipped

# measured SNR of each simulated file (noise = noisy - clean)
meas = {}
for s, y in noisy.items():
    n = y[:len(clean)] - clean[:len(y)]
    meas[s] = 10 * np.log10(np.sum(clean[:len(y)] ** 2) / np.sum(n ** 2))
print('measured SNR:', {s: round(v, 2) for s, v in meas.items()})

M = {'clean': logmel(clean, sr), **{s: logmel(y, sr) for s, y in noisy.items()}}
vmax = M['clean'].max(); vmin = vmax - 80          # one colour scale for every panel
ext = [0, dur, 0, 80]
WAVE_C = '#2F6690'


def draw_mel(ax, key, label):
    ax.imshow(M[key], origin='lower', aspect='auto', extent=ext, cmap='magma', vmin=vmin, vmax=vmax)
    ax.set_ylabel(label); ax.set_yticks([0, 40, 80])
    for a, b, _ in words:
        ax.axvline(a, color='white', lw=0.8, alpha=.5); ax.axvline(b, color='white', lw=0.8, alpha=.5)


def draw_tier(ax, segs, name, fc, fs):
    ax.set_xlim(0, dur); ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_ylabel(name, rotation=0, ha='right', va='center')
    for i, (a, b, lab) in enumerate(segs):
        ax.axvspan(a, b, color=fc[i % 2], ec='#555555', lw=0.6)
        ax.text((a + b) / 2, 0.5, lab, ha='center', va='center', fontsize=fs)


# 1) clean sample with transcript, waveform, log-mel and alignments
fig, axs = plt.subplots(4, 1, figsize=(14, 7.5), sharex=True, gridspec_kw={'height_ratios': [1.1, 2.2, 0.55, 0.55]})
axs[0].plot(t, clean, color=WAVE_C, lw=0.6); axs[0].set_ylabel('waveform'); axs[0].set_yticks([]); axs[0].set_ylim(-YLIM, YLIM)
draw_mel(axs[1], 'clean', 'log-mel band')
draw_tier(axs[2], words, 'words', ['#F8E1D2', '#F2C9AE'], 14)
draw_tier(axs[3], phones, 'phones', ['#EEEEEE', '#DDDDDD'], 10)
axs[3].set_xlabel('time (s)')
fig.suptitle(f'LibriSpeech dev-clean {UTT}  ·  “{transcript}”  ·  clean, {dur:.2f} s, 16 kHz', fontsize=16, fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/01_clean_sample_with_transcript.png', dpi=200); plt.close(fig)

# 2) one figure per noise level: waveform + log-mel, same scale as clean
for s in SNRS:
    y = noisy[s][:len(clean)]
    fig, axs = plt.subplots(3, 1, figsize=(14, 6), sharex=True, gridspec_kw={'height_ratios': [1.1, 2.2, 0.55]})
    axs[0].plot(t[:len(y)], y, color='#A6501A', lw=0.6); axs[0].set_ylabel('waveform'); axs[0].set_yticks([])
    axs[0].set_ylim(-YLIM, YLIM)
    draw_mel(axs[1], s, 'log-mel band')
    draw_tier(axs[2], words, 'words', ['#F8E1D2', '#F2C9AE'], 14)
    axs[2].set_xlabel('time (s)')
    fig.suptitle(f'{UTT}  ·  “{transcript}”  ·  white noise at {s} dB SNR (measured {meas[s]:.1f} dB)',
                 fontsize=16, fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{OUT}/02_noisy_{s}dB.png', dpi=200); plt.close(fig)

# 3) all five spectrograms stacked: clean, 20, 10, 5, 0 dB
fig, axs = plt.subplots(6, 1, figsize=(13, 11), sharex=True, gridspec_kw={'height_ratios': [0.5] + [1.6] * 5})
draw_tier(axs[0], words, 'words', ['#F8E1D2', '#F2C9AE'], 14)
for ax, key in zip(axs[1:], ['clean'] + SNRS):
    draw_mel(ax, key, 'clean' if key == 'clean' else f'{key} dB')
    ax.set_yticks([])
axs[-1].set_xlabel('time (s)')
fig.suptitle(f'“{transcript}” ({UTT})\nlog-mel spectrogram, clean and with white noise at 20, 10, 5 and 0 dB SNR',
             fontsize=15, fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/03_clean_vs_all_snrs.png', dpi=200); plt.close(fig)

# 4) clean vs 0 dB side by side (compact, for a half-slide)
fig, axs = plt.subplots(2, 2, figsize=(14, 5.2), sharex=True, gridspec_kw={'height_ratios': [1, 2.2]})
for col, (key, y, c, lab) in enumerate([('clean', clean, WAVE_C, 'Clean'), (0, noisy[0][:len(clean)], '#A6501A', 'White noise, 0 dB SNR')]):
    axs[0, col].plot(t[:len(y)], y, color=c, lw=0.6); axs[0, col].set_yticks([]); axs[0, col].set_title(lab, fontweight='bold')
    axs[0, col].set_ylim(-YLIM, YLIM)
    draw_mel(axs[1, col], key, 'log-mel band' if col == 0 else '')
    axs[1, col].set_xlabel('time (s)')
    for a, b, w in words:
        axs[1, col].text((a + b) / 2, 74, w, color='white', ha='center', va='top', fontsize=12, fontweight='bold')
fig.suptitle(f'“{transcript}” ({UTT})', fontsize=16, fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/04_clean_vs_0dB.png', dpi=200); plt.close(fig)

# audio, to play on the slide
sf.write(f'{OUT}/audio_clean.wav', clean, sr)
for s in SNRS:
    sf.write(f'{OUT}/audio_awgn_{s}dB.wav', noisy[s], sr)
with open(f'{OUT}/README.txt', 'w') as f:
    f.write(f'Exemplary sample: LibriSpeech dev-clean {UTT}, transcript "{transcript}", {dur:.2f} s, 16 kHz.\n'
            'Noisy versions: additive white Gaussian noise, the simulated copies used in the noise experiments\n'
            '(sal_final_dataset/simulation_runs/dev_clean_full/awgn/snr_*_db/). Measured SNR: '
            + ', '.join(f'{s} dB -> {meas[s]:.2f} dB' for s in SNRS) + '.\n'
            'Spectrograms: 80-band log-mel, 25 ms window, 10 ms hop, one colour scale (clean max - 80 dB) for all panels.\n'
            'Word/phone boundaries: Montreal Forced Aligner (sal_final_dataset/mfa_output/textgrids).\n'
            'Made by sal_project_experiments/docs/make_db_sample_figs.py\n')
print('written to', OUT, sorted(os.listdir(OUT)))
