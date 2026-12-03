"""Every filesystem location used by the pipeline, in one place."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

WORKSPACE = Path('/mnt/storage/puneeth/sal_project_experiments')
PROJECT = WORKSPACE / 'layerwise_cca'
DATASET = Path('/mnt/storage/puneeth/sal_final_dataset')

# Bulk I/O lives on the NVMe ext4 disk: /mnt/storage is NTFS via single-threaded ntfs-3g, and
# writing feature files there stalls the whole disk for other users (approved 2026-10-29).
FAST = Path('/home/spl-domain/puneeth_fastdata')
AUDIO_DIR = FAST / 'LibriSpeech' / 'dev-clean'  # byte-identical copy of DATASET/LibriSpeech/dev-clean
PHONE_CSV = DATASET / 'mfa_output' / 'phone_boundaries.csv'
WORD_CSV = DATASET / 'mfa_output' / 'word_boundaries.csv'

CONFIG = PROJECT / 'configs' / 'base_models.yaml'
SAMPLES_DIR = PROJECT / 'data' / 'samples'
FEATURES_DIR = FAST / 'layerwise_cca_features'  # was PROJECT / 'features' (revision 2 outputs remain there)
RESULTS_DIR = PROJECT / 'results'


def load_config(path: Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# Degraded copies of dev-clean (same utterances, same lengths, 16 kHz WAV), made in stage 1 of the
# earlier SAL project: awgn/snr_{0,5,10,20}_db and bandwidth/cutoff_{1000,2000,3400,4000}_hz.
SIM_DIR = DATASET / 'simulation_runs' / 'dev_clean_full'
CONDITIONS = {f'awgn{s}': f'awgn/snr_{s}_db' for s in (0, 5, 10, 20)} | \
             {f'lp{c}': f'bandwidth/cutoff_{c}_hz' for c in (1000, 2000, 3400, 4000)}
# Set by 02_extract_representations.py --condition; empty = clean LibriSpeech.
CONDITION = os.environ.get('LWCCA_CONDITION', '')


def audio_path(utt_id: str) -> Path:
    """Clean: LibriSpeech layout <speaker>/<chapter>/<utt_id>.flac; degraded: SIM_DIR/<condition>/<utt_id>.wav"""
    if CONDITION:
        return SIM_DIR / CONDITIONS[CONDITION] / f'{utt_id}.wav'
    speaker, chapter, _ = utt_id.split('-')
    return AUDIO_DIR / speaker / chapter / f'{utt_id}.flac'
