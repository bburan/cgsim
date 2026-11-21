'''
Psychophysical tasks; concrete tasks load lazily via :data:`cgsim.registry.TASK`.
'''
from .base import DetectionTask

__all__ = ['DetectionTask']
