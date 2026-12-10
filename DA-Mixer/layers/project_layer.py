import torch.nn as nn



class project_layer(nn.Module):
    def __init__(self, d_model, t_model, pred_len, dropout, enc_out, jump_conn='trunc'):
        super().__init__()

        self.enc_out = enc_out
        self.projector = nn.Linear(t_model, pred_len, bias=True)
        self.projector1 = nn.Linear(d_model, pred_len, bias=True)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)


    def forward(self, enc_out, enc_out1):

        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :self.enc_out]
        dec_out1 = self.projector1(enc_out1).permute(0, 2, 1)[:, :, :self.enc_out]
        dec_out = self.dropout(dec_out)
        dec_out1 = self.dropout1(dec_out1)
        dec_out = dec_out + dec_out1
        return dec_out
