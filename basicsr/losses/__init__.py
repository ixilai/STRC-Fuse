import importlib
import os

_folder = os.path.dirname(__file__)
for f in os.listdir(_folder):
    if f.endswith('_loss.py') or f.endswith('_losses.py'):
        importlib.import_module(f'basicsr.losses.{f[:-3]}')
