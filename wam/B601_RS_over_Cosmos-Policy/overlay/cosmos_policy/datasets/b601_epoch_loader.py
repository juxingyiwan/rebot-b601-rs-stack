"""Epoch-aware, resumable batch sampling for map-style B601 datasets."""

from torch.utils.data import BatchSampler


class EpochBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size, drop_last):
        super().__init__(sampler, batch_size, drop_last)
        self.epoch = 0
        self.batch_offset = 0

    def resume(self, optimizer_updates):
        if optimizer_updates < 0:
            raise ValueError("Optimizer updates cannot be negative")
        self.epoch, self.batch_offset = divmod(optimizer_updates, len(self))

    def __iter__(self):
        self.sampler.set_epoch(self.epoch)
        offset = self.batch_offset
        for index, batch in enumerate(super().__iter__()):
            if index >= offset:
                yield batch
        self.epoch += 1
        self.batch_offset = 0
