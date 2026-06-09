import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, kernel_size, padding):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.conv1d = nn.Conv1d(embedding_dim, embedding_dim, kernel_size, padding=padding)

    def forward(self, x):
        x = self.embedding(x)  # (B, T) -> (B, T, embedding_dim)
        x = x.transpose(1, 2)  # (B, T, embedding_dim) -> (B, embedding_dim, T)
        x = F.conv1d(x, self.conv1d.weight, bias=self.conv1d.bias, padding=self.conv1d.padding)
        return x


batch_size = 32
num_embeddings = 10  # Size of the vocabulary
embedding_dim = 64
seq_length = 512  # Length of the sequence
kernel_size = 3
padding = 1


def get_inputs():
    # Assume each element in the sequence is an index in the vocabulary
    x = torch.randint(0, num_embeddings, (batch_size, seq_length))
    return [x]


def get_init_inputs():
    return [num_embeddings, embedding_dim, kernel_size, padding]