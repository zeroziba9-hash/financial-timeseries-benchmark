import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size] if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = self.downsample(x)
        return self.relu(out + res)


class TCNRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=64, levels=3, kernel_size=3, dropout=0.1):
        super().__init__()
        layers = []
        in_ch = input_size
        for i in range(levels):
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, hidden_size, kernel_size, dilation, dropout))
            in_ch = hidden_size
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: [B, T, F] -> [B, F, T]
        z = x.transpose(1, 2)
        z = self.tcn(z)
        last = z[:, :, -1]
        return self.head(last).squeeze(-1)


class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.0, bidirectional=False):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1, :]).squeeze(-1)


class GRURegressor(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        o, _ = self.gru(x)
        return self.head(o[:, -1, :]).squeeze(-1)


class TransformerEncoderRegressor(nn.Module):
    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(input_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        z = self.in_proj(x)
        z = self.encoder(z)
        return self.head(z[:, -1, :]).squeeze(-1)


def build_finance_models(input_size: int, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.1):
    return {
        "LSTM": LSTMRegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout),
        "GRU": GRURegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout),
        "BiLSTM": LSTMRegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, bidirectional=True),
        "TransformerEnc": TransformerEncoderRegressor(input_size=input_size, d_model=hidden_size, nhead=4, num_layers=2, dim_feedforward=hidden_size * 2, dropout=dropout),
        "TCN": TCNRegressor(input_size=input_size, hidden_size=hidden_size, levels=3, kernel_size=3, dropout=dropout),
    }
