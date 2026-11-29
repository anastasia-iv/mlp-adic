"""Explicit digit readout into real tensors for optional hybrid models."""


def digit_readout(values, ring):
    """Return Python real-valued digit features, with the bridge visible."""
    return [float((ring.require_element(x) // ring.p**level) % ring.p) / (ring.p - 1)
            for x in values for level in range(ring.precision)]


def make_linear_decoder(native_width, classes, ring):
    from torch import nn
    return nn.Linear(native_width * ring.precision, classes)
