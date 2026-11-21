'''
Central backends; concrete classes load lazily via :data:`cgsim.registry.CENTRAL`.
'''
from .base import CentralBackend

__all__ = ['CentralBackend']
