import torch
import torch.nn as nn
import torch.fft

from layers.FourierProcessor import FourierProcessor
from layers.LinearBlock import LinearBlock




class TrendEncoder(nn.Module):
    def __init__(self, channel, time_steps, hidden_dim):
        super().__init__()
        self.FourierProcessor = FourierProcessor(channel, time_steps, hidden_dim)

        self.linear1 = LinearBlock(time_steps, hidden_dim)
        self.linear2 = LinearBlock(channel, hidden_dim)


        self.norm = nn.LayerNorm(time_steps)

    def forward(self, x):
        x1 = self.linear1(x).transpose(1,2)
        x1 = self.linear2(x1).transpose(1,2)

        x2 = self.FourierProcessor(x)

        return self.norm(x1 + x2 + x)


