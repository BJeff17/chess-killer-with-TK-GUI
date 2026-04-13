"""Compatibility facade for chess AI modules.

This keeps legacy imports working while the implementation is split into
smaller files:
- chess_model.py
- chess_encoding.py
- chess_play.py
- chess_checkpoint.py
- chess_training.py
"""

from chess_checkpoint import load_checkpoint, save_checkpoint
from chess_encoding import board_to_tensor, piece_to_id, player_to_id, time_encoding
from chess_model import ChessBrain, PieceEmbeddings, test_model_forward
from chess_play import (
    choose_best_move,
    evaluate_candidate_vs_champion,
    evaluate_model_vs_material_bot,
    evaluate_position,
    play_material_bot_move,
    play_model_match,
    play_model_vs_material_game,
    play_one_ai_move,
    play_self_game,
)
from chess_training import train, train_with_selection


def test():
    test_model_forward()


if __name__ == "__main__":
    test()
