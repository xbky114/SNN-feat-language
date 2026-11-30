"""Latest and best checkpoints, without numbered best-history files."""
import os
from pathlib import Path

from timm.utils import CheckpointSaver


class LatestBestCheckpointSaver(CheckpointSaver):
    def __init__(self, *args, interval=0, **kwargs):
        super().__init__(*args, **kwargs)
        if interval < 0:
            raise ValueError('checkpoint interval must be nonnegative')
        self.interval = interval
        self.window = None
        self.window_best = None

    def save_checkpoint(self, epoch, metric=None):
        assert epoch >= 0
        directory = Path(self.checkpoint_dir)
        temporary = directory / 'tmp.pth.tar'
        latest = directory / 'last.pth.tar'
        self._save(str(temporary), epoch, metric)
        os.replace(temporary, latest)
        if metric is not None and (self.best_metric is None or self.cmp(metric, self.best_metric)):
            best_temporary = directory / 'model_best.tmp'
            os.link(latest, best_temporary)
            os.replace(best_temporary, directory / 'model_best.pth.tar')
            self.best_metric, self.best_epoch = metric, epoch
        if self.interval and metric is not None:
            window = epoch // self.interval
            if window != self.window:
                self.window, self.window_best = window, None
            if self.window_best is None or self.cmp(metric, self.window_best):
                first = window * self.interval + 1
                last = (window + 1) * self.interval
                destination = directory / f'best-epoch-{first}-{last}.pth.tar'
                temporary = destination.with_suffix('.tmp')
                os.link(latest, temporary)
                os.replace(temporary, destination)
                self.window_best = metric
        return self.best_metric, self.best_epoch
