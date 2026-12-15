# Adapted from PierreAncey/FastPose-ViT, revision eb927feae9b7a015860a2cc0081062e89af6a9db.
# MIT License
#
# Copyright (c) 2025 Pierre Ancey
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math

from torch.optim.lr_scheduler import LRScheduler


class CosineWarmRestarts(LRScheduler):
    """Step zero sets the first update's LR. Call step() after each optimizer step.

    Each cycle uses offsets 0 through length-1, as in upstream compute_all_lrs.
    The minimum is the cosine floor; the next cycle starts at its maximum.
    """

    def __init__(self, optimizer, max_lr, min_lr, steps_per_epoch, cycle_epochs=10, multiplier=2):
        if not 0 < min_lr <= max_lr or min(steps_per_epoch, cycle_epochs, multiplier) < 1:
            raise ValueError("Invalid LR bounds or cycle lengths")
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.first_cycle = steps_per_epoch * cycle_epochs
        self.multiplier = multiplier
        super().__init__(optimizer)

    def get_lr(self):
        index = self.last_epoch
        length = self.first_cycle
        while index >= length:
            index -= length
            length *= self.multiplier
        lr = self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * index / length))
        return [lr * (base / self.max_lr) for base in self.base_lrs]
