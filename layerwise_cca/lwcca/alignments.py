"""Read MFA phone/word boundaries and map phones to the 39-phone ARPAbet set."""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .paths import PHONE_CSV, WORD_CSV

# Standard 39 ARPAbet phones (15 vowels + 24 consonants), stress removed.
PHONES_39 = [
    'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
    'B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R', 'S', 'SH',
    'T', 'TH', 'V', 'W', 'Y', 'Z', 'ZH',
]
NON_SPEECH = {'', 'sil', 'sp', 'spn'}


@dataclass(frozen=True)
class Segment:
    utt_id: str
    label: str
    start: float  # seconds
    end: float    # seconds


def to_phone39(phone: str) -> str | None:
    """'AH0' -> 'AH'; non-speech labels -> None."""
    if phone.strip().lower() in NON_SPEECH:
        return None
    base = re.sub(r'\d$', '', phone.strip().upper())
    if base not in PHONES_39:
        raise ValueError(f'Unexpected MFA phone {phone!r}')
    return base


def load_phone_segments(path: Path = PHONE_CSV) -> list[Segment]:
    segments = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            label = to_phone39(row['phone'])
            if label is not None:
                segments.append(Segment(row['utterance'], label, float(row['start']), float(row['end'])))
    return segments


def load_word_segments(path: Path = WORD_CSV) -> list[Segment]:
    segments = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            word = row['word'].strip().lower()
            if word and word not in NON_SPEECH and word != '<unk>':
                segments.append(Segment(row['utterance'], word, float(row['start']), float(row['end'])))
    return segments


def top_words(segments: list[Segment], k: int, vocab_file: str | None = None) -> list[str]:
    """k most frequent words. With `vocab_file` (one word per line, most frequent first, as the
    reference code's word.lst), take its first k entries that are not <unk>; otherwise rank by
    frequency in `segments`, ties broken alphabetically so the list is deterministic."""
    if vocab_file:
        ranked = [w.strip() for w in open(vocab_file) if w.strip() and w.strip() != '<unk>']
        return ranked[:k]
    counts = Counter(s.label for s in segments)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
