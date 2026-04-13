import math

import torch
from chessEngine import Bishop, ChessBoard, ChessPiece, King, Knight, Point2D, Queen, Rook


def piece_to_id(piece) -> int:
    if piece is None:
        return 0

    if type(piece) is ChessPiece:
        base = 1
    elif isinstance(piece, Knight):
        base = 2
    elif isinstance(piece, Bishop):
        base = 3
    elif isinstance(piece, Rook):
        base = 4
    elif isinstance(piece, Queen):
        base = 5
    elif isinstance(piece, King):
        base = 6
    else:
        base = 0

    if base == 0:
        return 0
    return base if piece.color else base + 6


def board_to_tensor(board: ChessBoard) -> torch.Tensor:
    x = torch.zeros((8, 8), dtype=torch.long)
    for cx in range(8):
        for cy in range(8):
            piece = board[Point2D(cx, cy)]()
            x[cx, cy] = piece_to_id(piece)
    return x


def player_to_id(color_to_move: bool) -> int:
    return 13 if color_to_move else 14


def time_encoding(
    ply: int,
    max_plies,
    repetition_count: int = 1,
    repetition_clip: int = 8,
) -> torch.Tensor:
    # If max_plies is unlimited, use a fixed period for a smooth phase signal.
    denom = 128 if (max_plies is None or int(max_plies) <= 0) else max(1, int(max_plies))
    angle = (2.0 * math.pi * float(ply)) / float(denom)
    rep_norm = min(float(max(1, repetition_count)), float(max(1, repetition_clip))) / float(max(1, repetition_clip))
    # Keep a compact 2D context vector: move phase + repetition pressure.
    return torch.tensor([math.sin(angle), rep_norm], dtype=torch.float32)
