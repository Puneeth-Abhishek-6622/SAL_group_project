#!/usr/bin/env python3
"""Step 2: one forward pass per dev-clean utterance; write frame-level and segment-pooled features.

  features/<variant>/frames.h5    for utterances in any frame sample set (layer-major, 20 ms grid):
                                  layer_0..layer_L [F, 768] (layer_0 = transformer input) and
                                  cnn_7 [F, 512] (CNN output), float16; plus utt_ids / offsets / lengths
  features/<variant>/frames10.h5  <utt_id>/cnn_1..cnn_6: CNN blocks box-pooled onto the 10 ms mel grid
                                  with the reference (kernel, stride) pairs, float16
  features/<variant>/segments.h5  {phone,word}_set{k}/layer_l [n_items, D] float32, mean-pooled with the
                                  reference rule (phones: middle third of the segment's frames)
The prescribed log-mel features come from scripts/02b_reference_mel.py.

<variant> is a model key from the config, optionally with suffix `_randinit`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.features import CNN_TO_MEL10, box_pool, load_audio, num_frames, segment_frames  # noqa: E402
from lwcca.models import LayerwiseModel, receptive_fields  # noqa: E402
from lwcca.paths import CONDITION, FEATURES_DIR, SAMPLES_DIR, audio_path, load_config  # noqa: E402


def load_samples(cfg):
    frame_utts, segs = set(), defaultdict(list)  # utt -> [(set_name, item_idx, start, end)]
    set_sizes = {}
    for k in range(cfg['num_sample_sets']):
        frame_utts.update(json.load(open(SAMPLES_DIR / f'frame_set{k}.json'))['items'][i]['utt_id']
                          for i in range(cfg['sampling']['frame']['utterances_per_set']))
        for span in ('phone', 'word'):
            items = json.load(open(SAMPLES_DIR / f'{span}_set{k}.json'))['items']
            set_sizes[f'{span}_set{k}'] = len(items)
            for i, it in enumerate(items):
                segs[it['utt_id']].append((f'{span}_set{k}', i, it['start'], it['end']))
    return sorted(frame_utts), segs, set_sizes


def frame_index(frame_utts):
    lengths = {u: num_frames(sf.info(str(audio_path(u))).frames) for u in frame_utts}
    offsets, off = {}, 0
    for u in frame_utts:
        offsets[u] = off
        off += lengths[u]
    return offsets, lengths, off


def write_index(h5, frame_utts, offsets, lengths):
    h5.create_dataset('utt_ids', data=np.array(frame_utts, dtype='S'))
    h5.create_dataset('offsets', data=np.array([offsets[u] for u in frame_utts]))
    h5.create_dataset('lengths', data=np.array([lengths[u] for u in frame_utts]))


def wait_for_gpu_memory(need_mib: int, max_wait_s: int = 8 * 3600) -> None:
    """Shared 12 GB GPU (cair server, 14 Nov 2026): a large-model extraction needs 2.8 GB, but a training run that
    has just handled a long batch holds up to 9.7 GB until its process ends. Wait here until enough memory is free
    (normally at the start of the next training run) instead of failing with CUDA out-of-memory.
    LWCCA_GPU_FREE_MIB sets the amount (0 = do not wait)."""
    import subprocess
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        try:
            free = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=30).stdout.split()[0])
        except Exception as e:  # no nvidia-smi: do not block
            print(f'GPU memory check failed ({e}); continuing', flush=True)
            return
        if free >= need_mib:
            print(f'GPU free {free} MiB >= {need_mib} MiB after {time.time() - t0:.0f}s wait', flush=True)
            return
        if int(time.time() - t0) % 1800 < 60:
            print(f'waiting for GPU memory: {free} MiB free, need {need_mib} MiB ({time.time() - t0:.0f}s)', flush=True)
        time.sleep(60)
    print(f'still under {need_mib} MiB free after {max_wait_s}s; trying anyway', flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variant', required=True, help='e.g. wav2vec2_base, hubert_base_randinit')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--condition', default='', help='degraded input, e.g. awgn10 (see lwcca.paths.CONDITIONS); '
                    'features go to <variant>__<condition>. Must match the LWCCA_CONDITION env var.')
    args = ap.parse_args()
    assert args.condition == CONDITION, 'set LWCCA_CONDITION to the same value as --condition'
    cfg = load_config()

    frame_utts, segs, set_sizes = load_samples(cfg)
    offsets, lengths, total = frame_index(frame_utts)
    print(f'Frame-set union: {len(frame_utts)} utterances, {total} frames; '
          f'segment utterances: {len(segs)}')

    rand_init = args.variant.endswith('_randinit')
    model_key = args.variant.removesuffix('_randinit')
    need = int(os.environ.get('LWCCA_GPU_FREE_MIB', '3300' if 'large' in model_key else '0'))
    if args.device.startswith('cuda') and need > 0:
        wait_for_gpu_memory(need)
    model = LayerwiseModel(cfg['models'][model_key]['checkpoint'], rand_init=rand_init,
                           seed=cfg['seed'], device=args.device)
    L = model.num_layers
    rfs = receptive_fields(model.conv_spec)
    final_rf, final_stride = rfs[-1]
    assert (final_rf, final_stride) == (400, 320), rfs
    print(f'{args.variant}: rand_init={rand_init} layers={L} normalize={model.normalize} '
          f'CNN (receptive field, stride) per block = {rfs}')

    out_name = f'{args.variant}__{args.condition}' if args.condition else args.variant
    out_dir = FEATURES_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    all_utts = sorted(set(frame_utts) | set(segs))
    frame_set = set(frame_utts)
    t0, max_hook_diff = time.time(), 0.0

    # Writes are sequential in frame order, so a chunk cache larger than one chunk per dataset
    # avoids re-reading/re-writing partially filled chunks on every utterance.
    with h5py.File(out_dir / 'frames.h5', 'w', rdcc_nbytes=256 * 2**20) as fh, \
            h5py.File(out_dir / 'frames10.h5', 'w') as f10:
        write_index(fh, frame_utts, offsets, lengths)
        fh.attrs.update(variant=args.variant, condition=args.condition or 'clean', checkpoint=cfg['models'][model_key]['checkpoint'],
                        rand_init=rand_init, layer0='transformer input = proj(CNN) + pos_conv (+ LayerNorm if post-LN), reference-code layer_results[0]; CNN output is cnn_7')
        fds, seg = {}, {}
        fds['cnn_7'] = fh.create_dataset('cnn_7', (total, 512), dtype='float16', chunks=(2048, 512))
        f10.attrs['cnn_to_mel10'] = json.dumps(CNN_TO_MEL10)
        for l in range(L + 1):
            d = model.model.encoder.embedding_dim
            fds[f'layer_{l}'] = fh.create_dataset(f'layer_{l}', (total, d), dtype='float16', chunks=(2048, d))
            for name, n in set_sizes.items():
                seg[(name, l)] = np.zeros((n, d), dtype=np.float32)  # filled in memory, written once
        filled = {name: np.zeros(n, bool) for name, n in set_sizes.items()}

        for j, u in enumerate(all_utts, start=1):
            wav = load_audio(u)
            T = num_frames(len(wav))
            out = model(wav, with_cnn=u in frame_set)
            for l, x in out.layer.items():
                assert x.shape[0] == T and np.isfinite(x).all(), (u, l, x.shape, T)
            if j <= 5:  # hooks must reproduce fairseq's own final output
                max_hook_diff = max(max_hook_diff, float(np.abs(model.final_output(wav) - model.post_encoder(out.layer[L])).max()))
            if u in frame_set:
                sl = slice(offsets[u], offsets[u] + T)
                for l, x in out.layer.items():
                    fds[f'layer_{l}'][sl] = x.astype(np.float16)
                fds['cnn_7'][sl] = out.cnn[7].astype(np.float16)
                g = f10.create_group(u)
                for i, (k, st) in CNN_TO_MEL10.items():
                    g.create_dataset(f'cnn_{i}', data=box_pool(out.cnn[i], k, st).astype(np.float16))
            for name, idx, s, e in segs.get(u, []):
                fr = segment_frames(s, e, T, middle_third=name.startswith('phone'))
                for l, x in out.layer.items():
                    seg[(name, l)][idx] = x[fr].mean(axis=0)
                filled[name][idx] = True
            if j % 250 == 0 or j == len(all_utts):
                print(f'[{j}/{len(all_utts)}] {time.time() - t0:.0f}s', flush=True)

        assert all(f.all() for f in filled.values()), 'some segments were not filled'
        with h5py.File(out_dir / 'segments.h5', 'w') as sh:
            sh.attrs.update(variant=args.variant, pooling='reference rule: frames floor(start/20ms)..ceil(end/20ms)-1; phones use the middle third')
            for (name, l), arr in seg.items():
                sh.create_dataset(f'{name}/layer_{l}', data=arr)
        assert max_hook_diff < 1e-3, f'hook output differs from fairseq output: {max_hook_diff}'
        summary = {'variant': args.variant, 'condition': args.condition or 'clean', 'rand_init': rand_init, 'utterances_processed': len(all_utts),
                   'frame_utterances': len(frame_utts), 'frames': total, 'segment_sets': set_sizes,
                   'max_abs_diff_hook_vs_fairseq_final': max_hook_diff, 'seconds': time.time() - t0}
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
