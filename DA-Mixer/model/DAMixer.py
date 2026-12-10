import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from einops.layers.torch import Rearrange
import math

from layers.TrendEncoder import TrendEncoder
from layers.SeasonalEncoder import SeasonalEncoder

from layers.decom_layer import series_decomp
from layers.Embed import DataEmbedding_inverted
from layers.project_layer import project_layer


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.layer_num = configs.e_layers
        self.enc_in = configs.c_out
        self.d_model = configs.d_model
        # Embedding
        self.decom_layer = series_decomp(configs.decom_size)


        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.t_model, configs.embed, configs.freq,
                                                    configs.dropout)

        self.enc_embedding1 = DataEmbedding_inverted(configs.seq_len, configs.t_model, configs.embed, configs.freq,
                                                    configs.dropout)

        self.class_strategy = configs.class_strategy



        self.TFHM = nn.ModuleList()
        self.TMSC = nn.ModuleList()

        self.DFM = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_model//2),
            nn.Dropout(configs.dropout1),
            nn.Linear(configs.d_model // 2, configs.d_model),
            nn.Dropout(configs.dropout1),
            nn.GELU()
        )

        for i in range(configs.e_layers):
            self.TFHM.append(TrendEncoder(configs.c_out, configs.t_model, configs.t_ff))
            self.TMSC.append(SeasonalEncoder(configs.c_out, configs.seq_len, configs.d_model, configs.d_ff, configs.n_heads))


        self.project_layer = project_layer(configs.d_model, configs.t_model, configs.pred_len, configs.dropout2, configs.c_out, jump_conn=configs.jump_conn)


    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        B, L, N = x_enc.shape # B L N


        sea_enc, trend_enc = self.decom_layer(x_enc)
        # Embedding
        # B L N -> B N E
        enc_out = self.enc_embedding(trend_enc, x_mark_enc)
        enc_out1 = self.enc_embedding1(sea_enc, x_mark_enc)


        for i in range(self.layer_num):
            f_enc_out = enc_out
            f_enc_out1 = enc_out1
            enc_out = self.TFHM[i](enc_out)
            enc_out1 = self.TMSC[i](enc_out1)
            res = f_enc_out - enc_out
            res1 =f_enc_out1 - enc_out1
            res = self.DFM(res)
            res1 = self.DFM(res1)

            enc_out = enc_out + enc_out * res1
            enc_out1 = enc_out1 + enc_out1 * res

        dec_out = self.project_layer(enc_out, enc_out1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]