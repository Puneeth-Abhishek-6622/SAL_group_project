"""SLURP utterance classification (scenario or action), one example per recording.

Added for sal_project_experiments (Pasad et al., ICASSP 2023, Sec. 4: "SLURP-action, SLURP-scenario
... using the same downstream classifier architecture as for the IC task of SUPERB").
Splits follow the official SLURP release: train = train.jsonl + train_synthetic.jsonl,
dev = devel.jsonl, test = test.jsonl. Every recording of an utterance is a separate example.
"""
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from torch.utils.data.dataset import Dataset

SAMPLE_RATE = 16000
SPLIT_FILES = {
    'train': ['train.jsonl', 'train_synthetic.jsonl'],
    'dev': ['devel.jsonl'],
    'test': ['test.jsonl'],
}


def read_split(text_dir, audio_dirs, split, label_key):
    """[(wav_path, label_string)] for every recording in the split whose audio exists."""
    examples, missing = [], 0
    for fname in SPLIT_FILES[split]:
        with open(os.path.join(text_dir, fname)) as f:
            for line in f:
                item = json.loads(line)
                for rec in item['recordings']:
                    path = next((os.path.join(d, rec['file']) for d in audio_dirs
                                 if os.path.isfile(os.path.join(d, rec['file']))), None)
                    if path is None:
                        missing += 1
                        continue
                    examples.append((path, item[label_key]))
    return examples, missing


class SlurpDataset(Dataset):
    def __init__(self, examples, label2id):
        self.examples = examples
        self.label2id = label2id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        path, label = self.examples[idx]
        wav, sr = sf.read(path, dtype='float32')
        assert sr == SAMPLE_RATE, (path, sr)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        # Unseen labels in dev/test map to -1 and always count as errors.
        return wav, np.array([self.label2id.get(label, -1)]), Path(path).stem

    def collate_fn(self, samples):
        return zip(*samples)
