import torch.nn as nn
from einops.layers.torch import Rearrange
from torch import Tensor
import os
import logging
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import math


class ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return  x + self.f(x)


class EEGNet(nn.Module):
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63):
        super().__init__()

        self.backbone = nn.Sequential(
                nn.Conv2d(1, 8, (1, 64), (1, 1)),
                nn.BatchNorm2d(8),
                nn.Conv2d(8, 16, (channels_num, 1), (1, 1)),
                nn.BatchNorm2d(16),
                nn.ELU(),
                nn.AvgPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),
                nn.Conv2d(16, 16, (1, 16), (1, 1)),
                nn.BatchNorm2d(16), 
                nn.ELU(),
                nn.Dropout2d(0.5)
            )
        
        # Use a dummy tensor to pass through the backbone to calculate the flattened dimension
        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels_num, eeg_sample_points)
            out = self.backbone(dummy)
            embedding_dim = out.shape[1] * out.shape[2] * out.shape[3]
        
        self.project = nn.Sequential(
            nn.Linear(embedding_dim, feature_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(feature_dim, feature_dim),
                nn.Dropout(0.5))),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, x):
        x = x.unsqueeze(dim=1)
        x = self.backbone(x)
        x = x.view(x.size(0), -1) 
        x = self.project(x)
        return x

class EEGProject(nn.Module):
    """EEGProject with an optional fixed input-smoothing control (Appendix B.8).

    ``smoothing_window=1`` (default) is the original model. A larger odd window applies a
    parameter-free, stride-1, centered moving average to each channel before flattening,
    so the input length and the trainable parameters are unchanged. The paper's
    input-smoothing control uses ``smoothing_window=51`` (204 ms at 250 Hz).
    """
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63,
                 smoothing_window=1):
        super().__init__()

        if smoothing_window < 1 or smoothing_window % 2 == 0:
            raise ValueError("smoothing_window must be a positive odd integer")
        if smoothing_window > eeg_sample_points:
            raise ValueError("smoothing_window cannot exceed eeg_sample_points")
        self.smoothing_window = smoothing_window
        self.temporal_smoothing = nn.AvgPool1d(
            kernel_size=smoothing_window,
            stride=1,
            padding=smoothing_window // 2,
            count_include_pad=False,
        )
        self.input_dim = eeg_sample_points * channels_num

        self.model = nn.Sequential(nn.Linear(self.input_dim, feature_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(feature_dim, feature_dim),
                nn.Dropout(0.3),
            )),
            nn.LayerNorm(feature_dim))

    def forward(self, x):
        if self.smoothing_window > 1:
            x = self.temporal_smoothing(x)
        x = x.reshape(x.shape[0], self.input_dim)
        x = self.model(x)
        return x


class TimeSharedLinear(nn.Module):
    """EEGProject's first projection with its time weights tied in blocks of ``share_block``.

    EEGProject's first layer is ``Linear(C*T -> D)`` with an independent weight
    ``W[d, c, t]`` for every channel and time sample. This module keeps only
    ``ceil(T / k)`` distinct time weights and repeats each over ``k`` consecutive samples,
    ``W[:, c, t] = U[:, c, floor(t / k)]``. The input itself is not smoothed or downsampled.

        k = 1   -> identical parameterization to EEGProject's first Linear
        k = 10  -> 40-ms blocks at 250 Hz (the weight-sharing control in Appendix B.8)
    """
    def __init__(self, channels_num, eeg_sample_points, feature_dim, share_block=1):
        super().__init__()
        if share_block < 1:
            raise ValueError("share_block must be a positive integer")
        self.C, self.T, self.k = channels_num, eeg_sample_points, share_block
        self.n_blocks = math.ceil(eeg_sample_points / share_block)
        self.weight = nn.Parameter(torch.empty(feature_dim, channels_num, self.n_blocks))
        self.bias = nn.Parameter(torch.zeros(feature_dim))
        # nn.Linear's default initialization with the effective fan-in C*T, so the output
        # scale matches EEGProject for every k.
        bound = 1.0 / math.sqrt(channels_num * eeg_sample_points)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # x: [B, C, T]
        w = self.weight.repeat_interleave(self.k, dim=2)[:, :, :self.T]   # [D, C, T]
        return torch.einsum('bct,dct->bd', x, w) + self.bias


class EEGProjectTimeShared(nn.Module):
    """EEGProject with time-axis weight sharing in its first projection (Appendix B.8).

    Identical to EEGProject (residual GELU-MLP, Dropout, LayerNorm, same output dimension)
    except that the first Linear is replaced by ``TimeSharedLinear(share_block=k)``.
    ``share_block=1`` recovers EEGProject.
    """
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63,
                 share_block=1, dropout=0.3):
        super().__init__()
        self.proj = TimeSharedLinear(channels_num, eeg_sample_points, feature_dim, share_block)
        self.head = nn.Sequential(
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(feature_dim, feature_dim),
                nn.Dropout(dropout),
            )),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, x):
        return self.head(self.proj(x))


class EEGLinear(nn.Module):
    """Bare linear map: flatten [C, T] -> single Linear -> feature_dim.

    The minimal-capacity encoder for the Linear control (Table 14). No nonlinearity,
    no residual MLP, no normalization -- unlike EEGProject, which wraps this same
    flatten+Linear in a residual GELU-MLP and a LayerNorm. Comparing the two under the
    identical contrastive objective isolates what (if anything) EEGProject's
    nonlinearity buys over an unconstrained linear space-time map.
    """
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63):
        super().__init__()
        self.input_dim = eeg_sample_points * channels_num
        self.model = nn.Linear(self.input_dim, feature_dim)

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        return self.model(x)


class EEGProjectWidth(nn.Module):
    """EEGProject's exact block (residual GELU-MLP + LayerNorm) at a decoupled hidden width.

    flatten [C, T]
      -> Linear(in -> W)
      -> ResidualAdd( x + [GELU -> Linear(W->W) -> Dropout] )
      -> LayerNorm(W)
      -> Linear(W -> feature_dim)            # final projection to the image-feature dim

    This is the capacity-sweep twin of EEGProject: it keeps every structural element that
    EEGProject has (residual, GELU, Dropout, LayerNorm) and varies ONLY the hidden width W.
    The trailing Linear(W -> feature_dim) decouples W from the output dim (EEGProject pins
    its width to feature_dim == image-feature dim). Sweeping W from small to large while
    holding the rest fixed traces accuracy against capacity for the deployed architecture
    rather than for a normalization-free proxy.
    """
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63,
                 hidden_dim=1024, dropout=0.3):
        super().__init__()
        self.input_dim = eeg_sample_points * channels_num
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout),
            )),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        return self.model(x)


class TSConvTemporal(nn.Module):
    """TSConv with its temporal pooling window and stride exposed (Appendix B.8).

    TSConv applies a temporal convolution followed by average pooling:

        nn.Conv2d(1, 40, (1, 25))      # conv kernel 25 samples = 100 ms
        nn.AvgPool2d((1, W), (1, S))   # original W = 51 (204 ms), S = 5 (20 ms)

    The refinement controls change only ``pool_window`` (W) and ``pool_stride`` (S), down to
    W = 5, S = 1 (20 / 4 ms). Defaults reproduce the original TSConv exactly. The flattened
    embedding size is derived from a dummy forward pass, so any (W, S) pair is valid.
    """
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63,
                 conv_kernel=25, pool_window=51, pool_stride=5, emb_channels=40):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, emb_channels, (1, conv_kernel), (1, 1)),
            nn.AvgPool2d((1, pool_window), (1, pool_stride)),
            nn.BatchNorm2d(emb_channels),
            nn.ELU(),
            nn.Conv2d(emb_channels, emb_channels, (channels_num, 1), (1, 1)),
            nn.BatchNorm2d(emb_channels),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Conv2d(emb_channels, emb_channels, (1, 1), stride=(1, 1))

        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels_num, eeg_sample_points)
            embedding_dim = self.projection(self.tsconv(dummy)).numel()

        self.proj_eeg = nn.Sequential(
            nn.Linear(embedding_dim, feature_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(feature_dim, feature_dim),
                nn.Dropout(0.5),
            )),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, x: Tensor):
        x = x.unsqueeze(dim=1)
        x = self.tsconv(x)
        x = self.projection(x)
        x = x.view(x.size(0), -1)
        return self.proj_eeg(x)


class TSConv(nn.Module):
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63):
        super().__init__()
        
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (channels_num, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        
        emb_size = 40
        self.projection = nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1))
        
        embedding_dim = (math.ceil((((eeg_sample_points - 25) + 1) - 51) / 5.) + 1) * 40
        self.proj_eeg = nn.Sequential(
            nn.Linear(embedding_dim, feature_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(feature_dim, feature_dim),
                nn.Dropout(0.5),
            )),
            nn.LayerNorm(feature_dim),
        )
    
    def forward(self, x:Tensor):
        x = x.unsqueeze(dim=1)
        x = self.tsconv(x)
        x = self.projection(x)
        x = x.view(x.size(0), -1)
        x = self.proj_eeg(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        )  # [d_model/2]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


class EEGTransformer(nn.Module):
    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63):
        super().__init__()
        
        d_model = 128
        nhead = 8
        num_layers = 4
        dim_feedforward = 512
        dropout = 0.1
        
        # Project input (channels) -> embedding dimension
        self.input_proj = nn.Linear(channels_num, d_model)
        # Positional encoding across time dimension
        self.pos_encoder = PositionalEncoding(d_model, eeg_sample_points)
        # Transformer encoder (batch_first=True for [B, S, D])
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        # Final projection to desired output dimension
        self.fc_out = nn.Linear(d_model, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: EEG data tensor of shape [batch_size, channels_num, seq_len].
        Returns:
            Tensor of shape [batch_size, output_dim].
        """
        # Rearrange to [batch_size, seq_len, channels_num]
        x = x.permute(0, 2, 1)
        # Project to embedding dimension
        x = self.input_proj(x)
        # Add positional encoding
        x = self.pos_encoder(x)
        # Transformer encoding
        x = self.transformer_encoder(x)
        # Pool across time (mean pooling)
        x = x.mean(dim=1)  # [batch_size, d_model]
        # Final feature projection
        x = self.fc_out(x)  # [batch_size, output_dim]
        return x

if __name__ == "__main__":
    # Example usage
    eeg_sample_points = 250
    channels_num = 17
    feature_dim = 1024
    model = EEGTransformer(feature_dim=feature_dim, eeg_sample_points=eeg_sample_points, channels_num=channels_num)
    
    # Create a dummy EEG input tensor with shape (batch_size, channels_num, eeg_sample_points)
    batch_size = 8
    dummy_eeg_input = torch.randn(batch_size, channels_num, eeg_sample_points)
    
    # Forward pass through the model
    output = model(dummy_eeg_input)
    print(output.shape)  # Expected output shape: (batch_size, feature_dim)
