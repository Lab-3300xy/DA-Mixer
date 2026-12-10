import torch
import torch.nn as nn


from layers.Transformer_EncDec import *
from layers.SelfAttention_Family import *




class SeasonalEncoder(nn.Module):
    def __init__(self, n_channels, seq_len, d_model, d_ff, n_heads):
        super().__init__()

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, 1, attention_dropout=0.1,
                                      output_attention=False, n_heads=n_heads), d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=0.1,
                    activation='gelu'
                ) for l in range(1)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )


    def forward(self, x):
        x, _ = self.encoder(x)
        # x = self.projector(x)
        # x = self.dropout(x)
        return x



# class SeasonalEncoder(nn.Module):
#     def __init__(self, n_channels, seq_len, d_model, d_ff, patch_sizes, stride=None):
#         super().__init__()
#
#         if stride is None:
#             self.stride=patch_sizes
#         else:
#             self.stride=stride
#
#         self.patch_num = 0
#         for i, patch_len in enumerate(patch_sizes):
#             self.patch_num += int((seq_len - patch_len) / self.stride[i] + 2)
#             # self.patch_num += 1
#         print(self.patch_num)
#         self.PatchProcessor = PatchProcessor(n_channels, seq_len, d_model, patch_sizes, self.stride)
#
#         self.encoder = Encoder(
#             [
#                 EncoderLayer(
#                     AttentionLayer(
#                         FullAttention(False, 1, attention_dropout=0.1,
#                                       output_attention=False, enc_in=self.patch_num, d_model=d_model, n_heads=8), d_model, 8),
#                     d_model,
#                     d_ff,
#                     dropout=0.1,
#                     activation='gelu'
#                 ) for l in range(1)
#             ],
#             norm_layer=torch.nn.LayerNorm(d_model)
#         )
#
#         self.projector = nn.Linear(self.patch_num * d_model, d_model)
#         self.dropout = nn.Dropout(0.1)
#
#     def forward(self, x):
#         b, n, m = x.shape
#         x = self.PatchProcessor(x)
#         x = x.view(b * n, self.patch_num, -1)
#         x, _ = self.encoder(x)
#         x = x.reshape(b, n, -1)
#         x = self.projector(x)
#         x = self.dropout(x)
#         return x



# if __name__ == "__main__":
#     # 参数设置
#     batch_size = 4
#     num_variables = 3
#     time_steps = 96
#
#     # 创建随机输入数据
#     x = torch.randn(batch_size, num_variables, time_steps)
#     print(f"输入形状: {x.shape}")
#
#     # 创建处理器
#     processor = SeasonalEncoder(num_variables, seq_len=time_steps, d_model=64, d_ff=64, patch_sizes=[12, 12, 12])
#
#     # 前向传播
#     output = processor(x)
#
#     print(f"输出形状: {output.shape}")
#     print(f"输入输出形状是否相同: {x.shape == output.shape}")
#     print(f"输出是否为实数: {torch.all(torch.isreal(output))}")
#
#     # 计算重构误差
#     reconstruction_error = torch.mean(torch.abs(x - output))
#     print(f"平均重构误差: {reconstruction_error.item():.6f}")
#
#     # 测试梯度
#     loss = output.mean()
#     loss.backward()
#     print("梯度计算完成")