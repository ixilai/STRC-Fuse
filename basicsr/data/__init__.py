import importlib
import os

_folder = os.path.dirname(__file__)
for f in os.listdir(_folder):
    if f.endswith('_dataset.py'):
        importlib.import_module(f'basicsr.data.{f[:-3]}')


from torch.utils.data import DataLoader
from ..utils import DATASET_REGISTRY


def build_dataset(dataset_opt):
    return DATASET_REGISTRY.get(dataset_opt['type'])(dataset_opt)


def build_dataloader(dataset, dataset_opt, num_gpu=1, dist=False, sampler=None, seed=None):
    phase = dataset_opt.get('phase', 'train')
    if phase == 'train':
        bs = dataset_opt.get('batch_size_per_gpu', 2)
        nw = dataset_opt.get('num_worker_per_gpu', 2)
        return DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=nw,
                          drop_last=True, pin_memory=True)
    # Keep the historical one-worker default, but allow inference to run in
    # restricted environments where DataLoader worker processes are disabled.
    nw = dataset_opt.get('num_worker_per_gpu', 1)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=nw, pin_memory=True)
