import math

import torch
import torch.nn as nn


class PieceEmbeddings(nn.Module):
    def __init__(self, n_embd=16, n_pieces=15):
        super(PieceEmbeddings, self).__init__()
        self.embds = nn.Embedding(n_pieces, n_embd)

    def forward(self, x):
        return self.embds(x)


class ChessBrain(nn.Module):
    def __init__(self, n_pieces=15, n_embd=16, hidden=256, dropout=0.15):
        super(ChessBrain, self).__init__()
        self.n_embd = n_embd
        self.piece_embds = PieceEmbeddings(n_embd=n_embd, n_pieces=n_pieces)

        in_features = 64 * n_embd + n_embd + 2
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def _prepare_inputs(self, x, player_embd_n, time_embd):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3 or x.shape[-2:] != (8, 8):
            raise ValueError("x must have shape (8, 8) or (B, 8, 8)")

        batch_size = x.shape[0]

        if not torch.is_tensor(player_embd_n):
            player_embd_n = torch.tensor(player_embd_n, device=x.device)
        player_embd_n = player_embd_n.to(device=x.device, dtype=torch.long)
        if player_embd_n.dim() == 0:
            player_embd_n = player_embd_n.repeat(batch_size)
        if player_embd_n.dim() != 1 or player_embd_n.shape[0] != batch_size:
            raise ValueError("player_embd_n must be scalar or shape (B,)")

        if not torch.is_tensor(time_embd):
            time_embd = torch.tensor(time_embd, dtype=torch.float32, device=x.device)
        time_embd = time_embd.to(device=x.device, dtype=torch.float32)
        if time_embd.dim() == 1:
            if time_embd.shape[0] != 2:
                raise ValueError("time_embd must have 2 values")
            time_embd = time_embd.unsqueeze(0).repeat(batch_size, 1)
        if time_embd.dim() != 2 or time_embd.shape != (batch_size, 2):
            raise ValueError("time_embd must have shape (2,) or (B, 2)")

        return x.long(), player_embd_n, time_embd

    def forward(self, x, player_embd_n, time_embd):
        x, player_embd_n, time_embd = self._prepare_inputs(x, player_embd_n, time_embd)

        board_embd = self.piece_embds(x).view(x.shape[0], -1)
        player_embd = self.piece_embds(player_embd_n)
        features = torch.cat((board_embd, player_embd, time_embd), dim=1)
        logits = self.mlp(features)
        return torch.tanh(logits)


def test_model_forward():
    model = ChessBrain()

    x = torch.randint(0, 13, (8, 8))
    out = model(x, 14, torch.tensor([math.sin(2), math.cos(2)]))
    print("single:", out.shape, out)

    xb = torch.randint(0, 13, (4, 8, 8))
    players = torch.tensor([13, 14, 13, 14])
    times = torch.stack(
        [
            torch.tensor([math.sin(1.0), math.cos(1.0)]),
            torch.tensor([math.sin(2.0), math.cos(2.0)]),
            torch.tensor([math.sin(3.0), math.cos(3.0)]),
            torch.tensor([math.sin(4.0), math.cos(4.0)]),
        ]
    )
    out_b = model(xb, players, times)
    print("batch:", out_b.shape, out_b)
