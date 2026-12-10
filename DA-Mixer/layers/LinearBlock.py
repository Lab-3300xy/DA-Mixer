import torch
import torch.nn as nn
import torch.nn.functional as F



class LinearBlock(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, activation='gelu'):
        super(LinearBlock, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = F.gelu if activation == "gelu" else F.relu
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dorpout = nn.Dropout(dropout)

    def forward(self, x_enc):
        x = self.linear1(x_enc)
        x = self.activation(x)
        x = self.dorpout(x)
        x = self.linear2(x)

        return x + x_enc

