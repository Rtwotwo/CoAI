"""Independent gradient updates, parameter groups and learning-rate schedules."""

from .adaptive.belief import AdaBelief, Yogi
from .adaptive.lamb import LAMB
from .matrix.shampoo import Shampoo
from .adaptive import Adadelta, Adafactor, Adagrad, Adam, Adamax, AdamW, NAdam, RAdam, RMSprop
from .matrix import Muon, orthogonalize
from .matrix.normuon import NorMuon
from .adaptive.cautious import CautiousAdamW
from .momentum import SGD
from .sign import Lion
from .factory import OPTIMIZERS, build_optimizer
from .schedule import warmup_cosine

__all__ = [
    "CautiousAdamW", "NorMuon",
    "AdaBelief", "LAMB", "Shampoo", "Yogi",
    "Adadelta", "Adafactor", "Adagrad", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSprop",
    "Muon", "orthogonalize",
    "SGD",
    "Lion",
    "OPTIMIZERS", "build_optimizer",
    "warmup_cosine",
]
