import torch
import torch.nn as nn
import torch.nn.functional as F

class MS_FFN(nn.Module):
    def __init__(self, d_model, d_ff, kenrel_size=[3,5], activation='gelu', dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)

        self.conv1x1_1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv1x1_2 = nn.Conv1d(d_ff, d_model, kernel_size=1)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

        self.conv3x3 = nn.Sequential(
            nn.Conv1d(d_ff, d_ff, kernel_size=kenrel_size[0], padding=kenrel_size[0] // 2),
            nn.GELU()
        )

        self.conv5x5 = nn.Sequential(
            nn.Conv1d(d_ff, d_ff, kernel_size=kenrel_size[1], padding=kenrel_size[1] // 2),
            nn.GELU()
        )

        self.conv3x3_1 = nn.Sequential(
            nn.Conv1d(d_ff, d_ff, kernel_size=kenrel_size[0], padding=kenrel_size[0] // 2),
            nn.GELU()
        )

        self.conv5x5_1 = nn.Sequential(
            nn.Conv1d(d_ff, d_ff, kernel_size=kenrel_size[1], padding=kenrel_size[1] // 2),
            nn.GELU()
        )

        self.linear1 = nn.Linear(d_ff, d_ff)
        self.linear2 = nn.Linear(d_ff, d_ff)


    def forward(self, x):

        y = x

        y = self.dropout(self.activation(self.conv1x1_1(y.transpose(-1, 1))))

        y3x3 = self.conv3x3(y)
        y5x5 = self.conv5x5(y)


        y3x3 = y3x3 + self.linear1(y5x5.transpose(1,2)).transpose(1,2)
        y5x5 = y5x5 + self.linear2(y3x3.transpose(1,2)).transpose(1,2)

        y3x3 = self.conv3x3_1(y3x3)
        y5x5 = self.conv5x5_1(y5x5)

        y = y3x3 + y5x5

        y = self.dropout(self.conv1x1_2(y).transpose(-1, 1))

        return self.norm(x + y)

