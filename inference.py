"""
This is an example dataset.py file that can be loaded dynamically by bonito
"""

from functools import partial
from pathlib import Path

import numpy as np
from torch.utils.data import RandomSampler

from bonito.data import ChunkDataSet

class ChunkLoader:

    def __init__(self, train_data, valid_data, **kwargs):
        self.train_data = train_data
        self.valid_data = valid_data

    def train_loader_kwargs(self, **kwargs):
        train_ds = ChunkDataSet(*self.train_data)
        return {
            "dataset": train_ds,
            "sampler": RandomSampler(train_ds, num_samples=kwargs["chunks"]),
        }

    def valid_loader_kwargs(self, **kwargs):
        valid_ds = ChunkDataSet(*self.valid_data)
        return {
            "dataset": valid_ds,
            "shuffle": False,
        }


def load_chunks(input_folder):
    chunks = np.load(input_folder / "chunks.npy").astype(np.float32)
    refs = np.load(input_folder / "references.npy").astype(np.int64)
    ref_lens = np.load(input_folder / "reference_lengths.npy").astype(np.int64)
    return chunks, refs, ref_lens


chunks, refs, lens = load_chunks(Path("/scratch/vjung/bonito/bonito/data/example_data_dna_r9.4.1_v0"))

# As an example, we take the first 1000 chunks for training and the last 100 for validation
# In practice more data will be required! 
train_data = chunks[:1000], refs[:1000], lens[:1000]
valid_data = chunks[100:], refs[100:], lens[100:]

Loader = partial(ChunkLoader, train_data, valid_data)

from bonito.transformer.model import Model
import toml
import torch

config_path = Path("/scratch/vjung/bonito/bonito/models/dna_r10.4.1_e8.2_400bps_sup@v5.2.0/config.toml")
with open(config_path, "r") as f:
    config = toml.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

m = Model(config).to(device)
m.eval()

sample = train_data[0][0,:]
sample = np.expand_dims(sample, axis=0)
sample = np.expand_dims(sample, axis=0)
sample = torch.from_numpy(sample).float().to(device)

print("Starting inference")
with torch.no_grad():
    out = m(sample)
    print(out)

from IPython import embed; embed()
