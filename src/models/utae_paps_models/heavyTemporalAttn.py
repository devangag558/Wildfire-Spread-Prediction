import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .p_encoding import PositionalEncoder

class HTAE2d(nn.Module):
    def __init__(
        self,
        in_channels=128,
        n_head=16,
        d_k=4,
        mlp=[256, 128],
        dropout=0.2,
        d_model=256,
        T=1000,
        return_att=True,
        positional_encoding=True,
    ):
        super(HTAE2d, self).__init__()
        self.in_channels = in_channels
        self.return_att = return_att
        self.n_head = n_head

        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, kernel_size=1)
        else:
            self.d_model = in_channels
            self.inconv = None

        assert mlp[0] == self.d_model, "The first element of mlp must equal d_model"

        if positional_encoding:
            self.positional_encoder = PositionalEncoder(self.d_model // n_head, T=T, repeat=n_head)
        else:
            self.positional_encoder = None

        self.attn_full = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=n_head,
            dropout=dropout,
            batch_first=True,
        )

        self.in_norm = nn.GroupNorm(num_groups=n_head, num_channels=self.in_channels)
        self.out_norm = nn.GroupNorm(num_groups=n_head, num_channels=mlp[-1])

        mlp_layers = []
        for i in range(len(mlp) - 1):
            mlp_layers.extend([
                nn.Linear(mlp[i], mlp[i + 1]),
                nn.BatchNorm1d(mlp[i + 1]),
                nn.ReLU(inplace=True)
            ])
        self.mlp = nn.Sequential(*mlp_layers)
        self.dropout = nn.Dropout(dropout)

        self.cls_token = nn.Parameter(torch.randn(1, self.d_model))

    def forward(self, x, batch_positions=None, pad_mask=None, return_comp=False):
        B, T, d, H, W = x.shape

        if pad_mask is not None:
            pad_mask = pad_mask.unsqueeze(-1).unsqueeze(-1).expand(B, T, H, W).permute(0, 2, 3, 1).contiguous().view(B * H * W, T)

        x_seq = x.permute(0, 3, 4, 1, 2).contiguous().view(B * H * W, T, d)

        x_seq = self.in_norm(x_seq.permute(0, 2, 1)).permute(0, 2, 1)

        if self.inconv is not None:
            x_seq = self.inconv(x_seq.permute(0, 2, 1)).permute(0, 2, 1)

        if self.positional_encoder is not None and batch_positions is not None:
            bp = batch_positions.unsqueeze(-1).unsqueeze(-1).expand(B, T, H, W)
            bp = bp.permute(0, 2, 3, 1).contiguous().view(B * H * W, T)
            pos_enc = self.positional_encoder(bp)
            x_seq = x_seq + pos_enc

        cls_tokens = self.cls_token.expand(B * H * W, -1).unsqueeze(1) 
        x_seq = torch.cat([cls_tokens, x_seq], dim=1)

        if pad_mask is not None:
            cls_pad = torch.zeros(B * H * W, 1, dtype=pad_mask.dtype, device=pad_mask.device)
            pad_mask = torch.cat([cls_pad, pad_mask], dim=1) 

        attn_output, attn_weights = self.attn_full(
            x_seq, x_seq, x_seq, key_padding_mask=pad_mask
        )
        attn_weights = attn_weights.unsqueeze(1).expand(-1, self.n_head, -1, -1)
        agg_out = attn_output[:, 0, :]
        agg_out = agg_out.view(B, H, W, self.d_model).permute(0, 3, 1, 2)

        mlp_in = agg_out.permute(0, 2, 3, 1)
        mlp_in = mlp_in.contiguous().view(B * H * W, self.d_model)
        mlp_out = self.dropout(self.mlp(mlp_in))
        mlp_out = mlp_out.view(B, H, W, -1)
        mlp_out = mlp_out.permute(0, 3, 1, 2)

        if self.out_norm is not None:
            mlp_out = self.out_norm(mlp_out)

        catta = attn_weights[:, :, 0, 1:]
        catta = catta.view(B, H, W, self.n_head, T).permute(3, 0, 4, 1, 2)

        if self.return_att:
            return mlp_out, catta
        else:
            return mlp_out
