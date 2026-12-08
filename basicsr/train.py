"""BasicSR-style train entry for STRC-Fuse.

Usage:
    python basicsr/train.py -opt options/train/train.yml
    python basicsr/train.py -opt options/train/train.yml --resume experiments/.../net_g_10000.pth
"""
import argparse
import os
import re
import sys
import time
import logging

# ensure repo root importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from basicsr.utils import parse_options, set_random_seed, get_root_logger, MessageLogger
from basicsr.data import build_dataset, build_dataloader
from basicsr.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, required=True)
    parser.add_argument('--resume', type=str, default=None,
                        help='path to checkpoint .pth to resume from, '
                             'e.g. experiments/.../net_g_10000.pth')
    args = parser.parse_args()
    opt = parse_options(args.opt, is_train=True)
    set_random_seed(opt.get('manual_seed', 0))

    # --- resume from checkpoint ---
    resume_iter = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu')
        # parse iteration from filename like net_g_10000.pth
        m = re.search(r'net_g_(\d+)\.pth', os.path.basename(args.resume))
        resume_iter = int(m.group(1)) if m else 0
        # inject into model via load_network
        opt['path']['pretrain_network_g'] = args.resume
        print(f"[resume] loading {args.resume} (iter {resume_iter})")

    log_file = os.path.join(opt['path']['log'], f"train_{opt['name']}.log")
    logger = get_root_logger(log_file=log_file)
    logger.info(f"Training: {opt['name']}")
    if resume_iter > 0:
        logger.info(f"Resuming from iter {resume_iter}")

    # datasets
    train_ds = build_dataset(opt['datasets']['train'])
    train_loader = build_dataloader(train_ds, opt['datasets']['train'])
    logger.info(f"train dataset size: {len(train_ds)}")

    val_loader = None
    if 'val' in opt['datasets']:
        val_ds = build_dataset(opt['datasets']['val'])
        val_loader = build_dataloader(val_ds, opt['datasets']['val'])
        logger.info(f"val dataset size: {len(val_ds)}")

    model = build_model(opt)

    # restore optimizer / scheduler state if saved in checkpoint
    if resume_iter > 0:
        state_path = os.path.join(os.path.dirname(args.resume), f'optimizer_{resume_iter}.pth')
        if os.path.isfile(state_path):
            opt_state = torch.load(state_path, map_location='cpu')
            model.optimizer.load_state_dict(opt_state['optimizer'])
            logger.info(f"Restored optimizer state from iter {resume_iter}")
            if model.scheduler is not None and 'scheduler' in opt_state:
                model.scheduler.load_state_dict(opt_state['scheduler'])
                logger.info(f"Restored scheduler state from iter {resume_iter}")
        else:
            logger.info(f"No optimizer state file found ({state_path}), starting fresh optimizer")

    total_iter = int(opt['train']['total_iter'])
    print_freq = int(opt['logger'].get('print_freq', 100))
    save_freq = int(opt['logger'].get('save_checkpoint_freq', 5000))
    val_freq = int(opt.get('val', {}).get('val_freq', 0))
    save_img = bool(opt.get('val', {}).get('save_img', True))

    msg_logger = MessageLogger(opt)
    current_iter = resume_iter
    start = time.time()
    done = False
    while not done:
        for data in train_loader:
            current_iter += 1
            if current_iter > total_iter:
                done = True
                break
            model.feed_data(data)
            model.optimize_parameters(current_iter)

            if current_iter % print_freq == 0:
                logd = dict(model.get_current_log())
                logd['iter'] = current_iter
                logd['lrs'] = model.get_current_learning_rate()
                msg_logger(logd)

            if current_iter % save_freq == 0:
                model.save(0, current_iter)

            if val_loader is not None and val_freq > 0 and current_iter % val_freq == 0:
                model.nondist_validation(val_loader, current_iter, save_img=save_img)

    model.save(0, current_iter)
    logger.info(f"training done in {(time.time()-start)/3600:.2f}h")


if __name__ == '__main__':
    main()
