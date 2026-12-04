"""Synthetic benchmark builders: deterministic scenes with exact ground truth.

`rotate_dataset` and `click_dataset` are generators, not solvers: they render a scene
from a seed, record the answer the renderer used, and never load a model. Importing
them costs nothing at runtime, so the experts do not depend on this package.
"""
