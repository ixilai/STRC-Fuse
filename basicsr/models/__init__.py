import importlib
import os

_folder = os.path.dirname(__file__)
for f in os.listdir(_folder):
    if f.endswith('_model.py'):
        importlib.import_module(f'basicsr.models.{f[:-3]}')


from ..utils import MODEL_REGISTRY


def build_model(opt):
    return MODEL_REGISTRY.get(opt['model_type'])(opt)
