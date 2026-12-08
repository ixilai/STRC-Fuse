import importlib
import os

_folder = os.path.dirname(__file__)
for f in os.listdir(_folder):
    if f.endswith('_arch.py'):
        importlib.import_module(f'basicsr.archs.{f[:-3]}')
