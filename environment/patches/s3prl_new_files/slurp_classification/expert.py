"""SLURP scenario/action classifier with the SUPERB IC (fluent_commands) head:
Linear(upstream_dim -> projector_dim) -> UtteranceLevel(MeanPooling) -> Linear(num_classes).
Only the data handling differs from s3prl/downstream/fluent_commands/expert.py (one label slot)."""
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributed import is_initialized
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, DistributedSampler

from ..model import *  # noqa: F401,F403  (UtteranceLevel, MeanPooling, ...)
from .dataset import SlurpDataset, read_split


class DownstreamExpert(nn.Module):
    def __init__(self, upstream_dim, downstream_expert, expdir, **kwargs):
        super().__init__()
        self.datarc = downstream_expert['datarc']
        self.modelrc = downstream_expert['modelrc']
        self.label_key = self.datarc['label']  # 'scenario' or 'action'
        self.expdir = expdir

        splits = {s: read_split(self.datarc['text_dir'], self.datarc['audio_dirs'], s, self.label_key)
                  for s in ('train', 'dev', 'test')}
        counts = Counter(label for _, label in splits['train'][0])
        self.labels = sorted(counts)
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        with open(Path(expdir) / 'data_summary.txt', 'w') as f:
            for s, (ex, missing) in splits.items():
                f.write(f'{s}: {len(ex)} recordings, {missing} missing audio files\n')
            f.write(f'{self.label_key} classes: {len(self.labels)}\n')
        self.train_dataset = SlurpDataset(splits['train'][0], self.label2id)
        self.dev_dataset = SlurpDataset(splits['dev'][0], self.label2id)
        self.test_dataset = SlurpDataset(splits['test'][0], self.label2id)

        model_cls = eval(self.modelrc['select'])
        model_conf = self.modelrc.get(self.modelrc['select'], {})
        self.projector = nn.Linear(upstream_dim, self.modelrc['projector_dim'])
        self.model = model_cls(input_dim=self.modelrc['projector_dim'],
                               output_dim=len(self.labels), **model_conf)
        self.objective = nn.CrossEntropyLoss()
        self.register_buffer('best_score', torch.zeros(1))

    def _loader(self, dataset, train):
        sampler = DistributedSampler(dataset) if (train and is_initialized()) else None
        return DataLoader(dataset, batch_size=self.datarc['train_batch_size' if train else 'eval_batch_size'],
                          shuffle=train and sampler is None, sampler=sampler,
                          num_workers=self.datarc['num_workers'], collate_fn=dataset.collate_fn)

    def get_dataloader(self, mode):
        return self._loader(getattr(self, f'{mode}_dataset'), train=(mode == 'train'))

    def forward(self, mode, features, labels, filenames, records, **kwargs):
        labels = torch.LongTensor([int(l[0]) for l in labels]).to(features[0].device)
        features_len = torch.IntTensor([len(f) for f in features]).to(features[0].device)
        features = self.projector(pad_sequence(features, batch_first=True))
        logits, _ = self.model(features, features_len)
        known = labels >= 0
        loss = self.objective(logits[known], labels[known]) if known.any() else logits.sum() * 0
        pred = logits.argmax(dim=-1)
        records['acc'] += (pred == labels).float().cpu().tolist()
        records['loss'].append(loss.item())
        records['filename'] += list(filenames)
        records['predict'] += [self.labels[i] for i in pred.cpu().tolist()]
        records['truth'] += [self.labels[i] if i >= 0 else '<unseen>' for i in labels.cpu().tolist()]
        return loss

    def log_records(self, mode, records, logger, global_step, **kwargs):
        save_names = []
        for key in ('acc', 'loss'):
            average = torch.FloatTensor(records[key]).mean().item()
            logger.add_scalar(f'slurp_{self.label_key}/{mode}-{key}', average, global_step=global_step)
            if key == 'acc':
                print(f'{mode} {key}: {average}')
                with open(Path(self.expdir) / 'log.log', 'a') as f:
                    f.write(f'{mode} at step {global_step}: {average}\n')
                    if mode == 'dev' and average > self.best_score:
                        self.best_score = torch.ones(1) * average
                        f.write(f'New best on {mode} at step {global_step}: {average}\n')
                        save_names.append(f'{mode}-best.ckpt')
        with open(Path(self.expdir) / f'{mode}_predict.csv', 'w') as f:
            f.writelines(f'{n},{p},{t}\n' for n, p, t in zip(records['filename'], records['predict'], records['truth']))
        return save_names
