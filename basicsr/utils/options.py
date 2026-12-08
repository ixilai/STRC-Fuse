import os
import yaml
import random
import numpy as np
import torch


def ordered_yaml():
    try:
        from yaml import CLoader as Loader, CDumper as Dumper
    except ImportError:
        from yaml import Loader, Dumper
    return Loader, Dumper


def parse_options(opt_path, is_train=True):
    Loader, _ = ordered_yaml()
    with open(opt_path, 'r') as f:
        opt = yaml.load(f, Loader=Loader)
    opt['is_train'] = is_train
    # paths
    if 'path' not in opt:
        opt['path'] = {}
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    exp_root = os.path.join(root, 'experiments' if is_train else 'results', opt['name'])
    opt['path'].setdefault('experiments_root', exp_root)
    opt['path'].setdefault('models', os.path.join(exp_root, 'models'))
    opt['path'].setdefault('training_states', os.path.join(exp_root, 'training_states'))
    opt['path'].setdefault('log', exp_root)
    opt['path'].setdefault('visualization', os.path.join(exp_root, 'visualization'))
    for p in opt['path'].values():
        if isinstance(p, str) and not os.path.isfile(p):
            os.makedirs(p, exist_ok=True)
    return opt


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
