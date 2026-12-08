from .utils import ARCH_REGISTRY, DATASET_REGISTRY, MODEL_REGISTRY, LOSS_REGISTRY

# import to trigger registration
from . import archs  # noqa
from . import data  # noqa
from . import losses  # noqa
from . import models  # noqa

__version__ = '0.1.0-strcfuse'
