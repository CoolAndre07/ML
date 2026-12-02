
import torch
from torch.utils.data import Dataset, DataLoader
import lightning as pl
from torch.nn.utils.rnn import pad_sequence


class MarkedSequence:
    def __init__(self, time, marks):
        # Keep source precision for likelihood evaluation; model inputs stay float32.
        self.raw_time = torch.tensor(time, dtype=torch.float64)
        self.time = self.raw_time.to(torch.float32)
        self.marks = torch.tensor(marks, dtype=torch.long)

        if len(self.time) != len(self.marks):
            raise ValueError("Time and marks must have equal lengths")

        if len(self.time) == 0:
            raise ValueError("Empty sequence")

        if not torch.all(self.raw_time[1:] >= self.raw_time[:-1]):
            raise ValueError("Event times must be sorted")

        self.last_time = self.time[-1]


class MarkedBatch:
    def __init__(self, time, marks, mask, last_time, raw_time):
        self.time = time
        self.raw_time = raw_time
        self.marks = marks
        self.mask = mask
        self.last_time = last_time

    @property
    def device(self):
        return self.time.device

    @property
    def batch_size(self):
        return self.time.shape[0]

    @property
    def seq_len(self):
        return self.time.shape[1]

    def to(self, device):
        self.time = self.time.to(device)
        self.raw_time = self.raw_time.to(device)
        self.marks = self.marks.to(device)
        self.mask = self.mask.to(device)
        self.last_time = self.last_time.to(device)
        return self

    @staticmethod
    def from_sequence_list(sequences):
        times = [s.time for s in sequences]
        raw_times = [s.raw_time for s in sequences]
        marks = [s.marks for s in sequences]

        time = pad_sequence(times, batch_first=True, padding_value=0.0)
        raw_time = pad_sequence(raw_times, batch_first=True, padding_value=0.0)
        marks = pad_sequence(marks, batch_first=True, padding_value=0)

        lengths = torch.tensor([len(s.time) for s in sequences])
        positions = torch.arange(time.shape[1]).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1)

        last_time = torch.stack([s.last_time for s in sequences])

        return MarkedBatch(time, marks, mask, last_time, raw_time)


class MarkedDataset(Dataset):
    def __init__(self, records):
        self.sequences = [
            MarkedSequence(
                time=row["time_since_start"],
                marks=row["type_event"]
            )
            for row in records
        ]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]


class MarkedDataModule(pl.LightningDataModule):
    def __init__(self, hf_data, batch_size=32, num_workers=2):
        super().__init__()
        self.hf_data = hf_data
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_data = MarkedDataset(self.hf_data["train"])
        self.val_data = MarkedDataset(self.hf_data["validation"])
        self.test_data = MarkedDataset(self.hf_data["test"])

        self.n_marks = int(self.hf_data["train"][0].get("dim_process", max(self.hf_data["train"][0]["type_event"]) + 1))
        self.n_max = max(len(s.time) for s in self.train_data.sequences)

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=MarkedBatch.from_sequence_list,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=MarkedBatch.from_sequence_list,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=MarkedBatch.from_sequence_list,
            num_workers=self.num_workers,
            pin_memory=True
        )
