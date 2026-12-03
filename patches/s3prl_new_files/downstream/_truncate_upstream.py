"""Skip the transformer layers above the selected one (14 Nov 2026, cair server).

With `-l L` a probe reads only hidden state L of the frozen upstream model, but s3prl runs all layers and then picks
one. Hidden state i (i < number of layers) is the input of encoder layer i, so layers L+1 ... are never needed.
Removing them from `model.encoder.layers` leaves hidden state L unchanged (checked: identical values) and saves their
computation. Nothing is removed for the last hidden state (the encoder output), for the weighted sum of all layers
(`-l` not given), for a trainable upstream, or when S3PRL_NO_TRUNCATE=1.
"""
import os


def truncate_upstream(upstream, layer_selection, trainable=False):
    """Return the number of encoder layers removed (0 if nothing was changed)."""
    # S3PRL_TRUNCATE_TRAINABLE=1 (28 Nov): also for a trainable upstream (layers above L never reach hidden state L);
    # must then be set for training and testing alike, since the saved upstream has only the kept layers.
    if trainable and os.environ.get('S3PRL_TRUNCATE_TRAINABLE') != '1':
        return 0
    if os.environ.get('S3PRL_NO_TRUNCATE') == '1' or not isinstance(layer_selection, int):
        return 0
    encoder = getattr(getattr(upstream, 'model', None), 'encoder', None)
    layers = getattr(encoder, 'layers', None)
    if layers is None or not hasattr(layers, '__len__'):
        return 0
    total, keep = len(layers), layer_selection + 1      # layer L itself must still be called: its input is state L
    if layer_selection < 0 or keep >= total:
        return 0
    encoder.layers = layers[:keep]
    print(f'[Runner] - upstream truncated: hidden state {layer_selection} selected, '
          f'{total - keep} of {total} encoder layers skipped (same values, less computation)')
    return total - keep
