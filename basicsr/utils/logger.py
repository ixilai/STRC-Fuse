import logging
import os
import sys
import time


_loggers = {}


def get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=None):
    if logger_name in _loggers:
        return _loggers[logger_name]
    logger = logging.getLogger(logger_name)
    logger.setLevel(log_level)
    logger.propagate = False
    fmt = logging.Formatter('%(asctime)s %(levelname)s: %(message)s', '%Y-%m-%d %H:%M:%S')
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    _loggers[logger_name] = logger
    return logger


class MessageLogger:
    def __init__(self, opt, start_iter=1):
        self.opt = opt
        self.start_iter = start_iter
        self.start_time = time.time()
        self.logger = get_root_logger()

    def __call__(self, log_vars):
        it = log_vars.pop('iter')
        msg = f"[iter {it}] "
        lr = log_vars.pop('lrs', None)
        if lr is not None:
            msg += f"lr:{lr:.2e} "
        for k, v in log_vars.items():
            msg += f"{k}:{v:.4f} "
        self.logger.info(msg)
