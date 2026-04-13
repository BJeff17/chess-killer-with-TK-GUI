import copy
import random
from typing import Callable, Dict, List, Optional, Tuple

import torch
from chessEngine import Bishop, ChessBoard, ChessPiece, King, Knight, Point2D, Queen, Rook
from chess_encoding import board_to_tensor, player_to_id, time_encoding
from chess_model import ChessBrain


MATERIAL_VALUES = {
    "Pawn": 1,
    "Knight": 3,
    "Bishop": 3,
    "Rook": 5,
    "Queen": 9,
    "King": 0,
}

MAX_MATERIAL_SWING = 39.0


def board_state_key(board: ChessBoard, color_to_move: bool) -> Tuple:
    board_flat = tuple(int(v) for v in board_to_tensor(board).view(-1).tolist())
    en_passant = None
    if board.enPassantTarget is not None:
        en_passant = (board.enPassantTarget.x, board.enPassantTarget.y)
    castling = (
        bool(board.castlingRights[True][0]),
        bool(board.castlingRights[True][1]),
        bool(board.castlingRights[False][0]),
        bool(board.castlingRights[False][1]),
    )
    return (board_flat, bool(color_to_move), en_passant, castling)


def _material_balance(board: ChessBoard, perspective_color: bool) -> float:
    own = 0.0
    opp = 0.0
    for x in range(8):
        for y in range(8):
            p = board[Point2D(x, y)]()
            if p is None:
                continue
            val = float(MATERIAL_VALUES.get(p.name, 0))
            if p.color == perspective_color:
                own += val
            else:
                opp += val
    return own - opp


def _material_target_component(board: ChessBoard, perspective_color: bool) -> float:
    # Normalize and squash to keep it in a stable target range.
    bal = _material_balance(board, perspective_color) / MAX_MATERIAL_SWING
    return float(torch.tanh(torch.tensor(bal * 2.5)).item())


def _is_theoretical_draw(board: ChessBoard) -> bool:
    white_minors = 0
    black_minors = 0
    white_other = 0
    black_other = 0

    for x in range(8):
        for y in range(8):
            p = board[Point2D(x, y)]()
            if p is None or isinstance(p, King):
                continue

            is_minor = isinstance(p, (Knight, Bishop)) or type(p) is ChessPiece
            is_pawn = type(p) is ChessPiece
            if isinstance(p, (Queen, Rook)) or is_pawn:
                if p.color:
                    white_other += 1
                else:
                    black_other += 1
            elif is_minor:
                if p.color:
                    white_minors += 1
                else:
                    black_minors += 1

    if white_other > 0 or black_other > 0:
        return False

    # Sufficient practical condition: only kings and at most one minor per side.
    return white_minors <= 1 and black_minors <= 1


def choose_material_bot_move(
    board: ChessBoard,
    color_to_move: bool,
    jitter: float = 0.03,
) -> Optional[Tuple[ChessPiece, Point2D]]:
    legal_moves = board.get_all_legal_moves(color_to_move)
    if not legal_moves:
        return None

    best_move = None
    best_score = -1e9
    opp = not color_to_move

    for move in legal_moves:
        sim_board = _simulate_move(board, move)
        if sim_board is None:
            continue

        st = sim_board.get_game_state(opp)
        if st == "checkmate":
            score = 1e6
        else:
            score = _material_balance(sim_board, color_to_move)

        score += random.uniform(-jitter, jitter)
        if score > best_score:
            best_score = score
            best_move = move

    return best_move if best_move is not None else random.choice(legal_moves)


def play_material_bot_move(
    board: ChessBoard,
    color_to_move: bool,
    random_move_prob: float = 0.10,
) -> Tuple[bool, bool, Dict[str, object]]:
    legal_moves = board.get_all_legal_moves(color_to_move)
    if not legal_moves:
        return False, color_to_move, {"reason": "no-legal-move", "q": 0.0}

    if random.random() < random_move_prob:
        piece, to_pos = random.choice(legal_moves)
    else:
        bot_move = choose_material_bot_move(board, color_to_move)
        if bot_move is None:
            return False, color_to_move, {"reason": "no-legal-move", "q": 0.0}
        piece, to_pos = bot_move

    from_pos = Point2D(piece.position.x, piece.position.y)
    ok = board.move_piece(piece, Point2D(to_pos.x, to_pos.y))
    if not ok:
        return False, color_to_move, {"reason": "engine-rejected-move", "q": 0.0}

    info = {
        "from": (from_pos.x, from_pos.y),
        "to": (to_pos.x, to_pos.y),
        "q": 0.0,
        "rep": 1.0,
    }
    return True, (not color_to_move), info


@torch.no_grad()
def evaluate_position(
    model: ChessBrain,
    board: ChessBoard,
    color_to_move: bool,
    ply: int,
    max_plies: int,
    device: str = "cpu",
    repetition_count: int = 1,
) -> float:
    model.eval()
    x = board_to_tensor(board).to(device)
    p = torch.tensor(player_to_id(color_to_move), dtype=torch.long, device=device)
    t = time_encoding(ply, max_plies, repetition_count=repetition_count).to(device)
    v = model(x, p, t).squeeze().item()
    return float(v)


def _simulate_move(board: ChessBoard, move: Tuple[ChessPiece, Point2D]) -> Optional[ChessBoard]:
    piece, to_pos = move
    sim_board = copy.deepcopy(board)
    from_pos = Point2D(piece.position.x, piece.position.y)
    sim_piece = sim_board[from_pos]()
    if sim_piece is None:
        return None

    ok = sim_board.move_piece(sim_piece, Point2D(to_pos.x, to_pos.y))
    if not ok:
        return None
    return sim_board


def _terminal_score_for_root(
    board: ChessBoard,
    color_to_move: bool,
    root_color: bool,
    draw_penalty: float,
    stalemate_extra_penalty: float,
):
    if _is_theoretical_draw(board):
        return float(draw_penalty), True

    state = board.get_game_state(color_to_move)
    if state == "checkmate":
        winner_is_white = not color_to_move
        root_wins = winner_is_white if root_color else (not winner_is_white)
        return (1.0 if root_wins else -1.0), True

    if state == "stalemate":
        return float(draw_penalty + stalemate_extra_penalty), True

    return 0.0, False


def _score_candidate_moves_oneply(
    model: ChessBrain,
    board: ChessBoard,
    color_to_move: bool,
    ply: int,
    max_plies,
    device: str,
    state_counts: Optional[Dict[Tuple, int]],
    repetition_penalty: float,
):
    legal_moves = board.get_all_legal_moves(color_to_move)
    scored_moves: List[Tuple[Tuple[ChessPiece, Point2D], float]] = []
    next_player = not color_to_move
    next_ply = ply + 1

    for move in legal_moves:
        sim_board = _simulate_move(board, move)
        if sim_board is None:
            continue

        rep_count = 1
        if state_counts is not None:
            rep_count = state_counts.get(board_state_key(sim_board, next_player), 0) + 1

        v_next = evaluate_position(
            model,
            sim_board,
            next_player,
            next_ply,
            max_plies,
            device=device,
            repetition_count=rep_count,
        )
        q_curr = -v_next
        if state_counts is not None and repetition_penalty > 0.0:
            q_curr -= repetition_penalty * float(rep_count - 1)
        scored_moves.append((move, float(q_curr)))

    return scored_moves


def _sample_move_from_scores(
    scored_moves: List[Tuple[Tuple[ChessPiece, Point2D], float]],
    temperature: float,
    noise_std: float,
):
    if not scored_moves:
        return None, 0.0

    if temperature <= 1e-6:
        best_move, best_q = max(scored_moves, key=lambda x: x[1])
        return best_move, float(best_q)

    scores = torch.tensor([q for _, q in scored_moves], dtype=torch.float32)
    if noise_std > 0.0:
        scores = scores + noise_std * torch.randn_like(scores)
    probs = torch.softmax(scores / max(1e-6, float(temperature)), dim=0)
    idx = torch.multinomial(probs, num_samples=1).item()
    sel_move, sel_q = scored_moves[idx]
    return sel_move, float(sel_q)


def _rollout_product_score(
    model: ChessBrain,
    board: ChessBoard,
    color_to_move: bool,
    root_color: bool,
    ply: int,
    max_plies,
    depth: int,
    device: str,
    repetition_draw: int,
    repetition_penalty: float,
    rollout_temperature: float,
    rollout_noise_std: float,
    draw_penalty: float,
    stalemate_extra_penalty: float,
    value_scale: float,
):
    sim_board = copy.deepcopy(board)
    sim_color = color_to_move
    sim_ply = int(ply)
    product_score = 1.0
    state_counts: Dict[Tuple, int] = {board_state_key(sim_board, sim_color): 1}

    for _ in range(max(1, depth)):
        curr_key = board_state_key(sim_board, sim_color)
        if state_counts.get(curr_key, 0) >= repetition_draw:
            return float(draw_penalty)

        terminal_score, done = _terminal_score_for_root(
            sim_board,
            sim_color,
            root_color,
            draw_penalty,
            stalemate_extra_penalty,
        )
        if done:
            return terminal_score

        rep = state_counts.get(curr_key, 1)
        v = evaluate_position(
            model,
            sim_board,
            sim_color,
            sim_ply,
            max_plies,
            device=device,
            repetition_count=rep,
        )
        signed_v = v if sim_color == root_color else -v
        factor = max(0.05, min(1.95, 1.0 + value_scale * float(signed_v)))
        product_score *= factor

        scored = _score_candidate_moves_oneply(
            model,
            sim_board,
            sim_color,
            sim_ply,
            max_plies,
            device,
            state_counts,
            repetition_penalty,
        )
        move, _ = _sample_move_from_scores(scored, rollout_temperature, rollout_noise_std)
        if move is None:
            return float(draw_penalty)

        piece, to_pos = move
        sim_piece = sim_board[Point2D(piece.position.x, piece.position.y)]()
        if sim_piece is None:
            return float(draw_penalty)
        if not sim_board.move_piece(sim_piece, Point2D(to_pos.x, to_pos.y)):
            return float(draw_penalty)

        sim_color = not sim_color
        sim_ply += 1
        nk = board_state_key(sim_board, sim_color)
        state_counts[nk] = state_counts.get(nk, 0) + 1

    terminal_score, done = _terminal_score_for_root(
        sim_board,
        sim_color,
        root_color,
        draw_penalty,
        stalemate_extra_penalty,
    )
    if done:
        return terminal_score

    rep = state_counts.get(board_state_key(sim_board, sim_color), 1)
    v_leaf = evaluate_position(
        model,
        sim_board,
        sim_color,
        sim_ply,
        max_plies,
        device=device,
        repetition_count=rep,
    )
    signed_leaf = v_leaf if sim_color == root_color else -v_leaf
    factor = max(0.05, min(1.95, 1.0 + value_scale * float(signed_leaf)))
    product_score *= factor
    return float(product_score - 1.0)


def choose_best_move(
    model: ChessBrain,
    board: ChessBoard,
    color_to_move: bool,
    ply: int,
    max_plies: int,
    epsilon: float = 0.10,
    device: str = "cpu",
    state_counts: Optional[Dict[Tuple, int]] = None,
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    temperature: float = 0.35,
    noise_std: float = 0.02,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 12,
    rollout_temperature: float = 0.25,
    rollout_noise_std: float = 0.01,
    draw_penalty: float = -0.08,
    stalemate_extra_penalty: float = -0.04,
    value_scale: float = 0.60,
    out_details: Optional[Dict[str, object]] = None,
) -> Tuple[Optional[Tuple[ChessPiece, Point2D]], float]:
    legal_moves = board.get_all_legal_moves(color_to_move)
    if not legal_moves:
        return None, 0.0

    if random.random() < epsilon:
        selected = random.choice(legal_moves)
        if out_details is not None:
            fp = selected[0].position
            tp = selected[1]
            out_details["candidates"] = [
                {
                    "from": (fp.x, fp.y),
                    "to": (tp.x, tp.y),
                    "score": 0.0,
                }
            ]
            out_details["selected"] = {
                "from": (fp.x, fp.y),
                "to": (tp.x, tp.y),
                "score": 0.0,
                "reason": "epsilon-random",
            }
        return selected, 0.0

    if search_mode != "mcts":
        scored_moves = _score_candidate_moves_oneply(
            model,
            board,
            color_to_move,
            ply,
            max_plies,
            device,
            state_counts,
            repetition_penalty,
        )
        move, q = _sample_move_from_scores(scored_moves, temperature, noise_std)
        if out_details is not None:
            cands = []
            for m, s in sorted(scored_moves, key=lambda x: x[1], reverse=True):
                fp = m[0].position
                tp = m[1]
                cands.append({"from": (fp.x, fp.y), "to": (tp.x, tp.y), "score": float(s)})
            out_details["candidates"] = cands
            if move is not None:
                fp = move[0].position
                tp = move[1]
                out_details["selected"] = {
                    "from": (fp.x, fp.y),
                    "to": (tp.x, tp.y),
                    "score": float(q),
                    "reason": "oneply",
                }
        return move, q

    scored_moves: List[Tuple[Tuple[ChessPiece, Point2D], float]] = []
    sims = max(1, int(simulations_per_move))
    for move in legal_moves:
        sim_board = _simulate_move(board, move)
        if sim_board is None:
            continue

        move_scores = []
        for _ in range(sims):
            rs = _rollout_product_score(
                model=model,
                board=sim_board,
                color_to_move=not color_to_move,
                root_color=color_to_move,
                ply=ply + 1,
                max_plies=max_plies,
                depth=lookahead_depth,
                device=device,
                repetition_draw=repetition_draw,
                repetition_penalty=repetition_penalty,
                rollout_temperature=rollout_temperature,
                rollout_noise_std=rollout_noise_std,
                draw_penalty=draw_penalty,
                stalemate_extra_penalty=stalemate_extra_penalty,
                value_scale=value_scale,
            )
            move_scores.append(rs)

        avg_score = float(sum(move_scores) / float(len(move_scores)))
        if state_counts is not None and repetition_penalty > 0.0:
            k = board_state_key(sim_board, not color_to_move)
            seen = state_counts.get(k, 0)
            avg_score -= repetition_penalty * float(seen)
        scored_moves.append((move, avg_score))

    if not scored_moves:
        return random.choice(legal_moves), 0.0

    move, q = _sample_move_from_scores(scored_moves, temperature, noise_std)
    if out_details is not None:
        cands = []
        for m, s in sorted(scored_moves, key=lambda x: x[1], reverse=True):
            fp = m[0].position
            tp = m[1]
            cands.append({"from": (fp.x, fp.y), "to": (tp.x, tp.y), "score": float(s)})
        out_details["candidates"] = cands
        if move is not None:
            fp = move[0].position
            tp = move[1]
            out_details["selected"] = {
                "from": (fp.x, fp.y),
                "to": (tp.x, tp.y),
                "score": float(q),
                "reason": "mcts",
            }
    return move, q


def play_one_ai_move(
    model: ChessBrain,
    board: ChessBoard,
    color_to_move: bool,
    ply: int,
    max_plies: int = 300,
    epsilon: float = 0.05,
    device: str = "cpu",
    state_counts: Optional[Dict[Tuple, int]] = None,
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    temperature: float = 0.35,
    noise_std: float = 0.02,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 12,
    rollout_temperature: float = 0.25,
    rollout_noise_std: float = 0.01,
    draw_penalty: float = -0.08,
    stalemate_extra_penalty: float = -0.04,
    value_scale: float = 0.60,
) -> Tuple[bool, bool, Dict[str, object]]:
    search_details: Dict[str, object] = {}
    move, q = choose_best_move(
        model=model,
        board=board,
        color_to_move=color_to_move,
        ply=ply,
        max_plies=max_plies,
        epsilon=epsilon,
        device=device,
        state_counts=state_counts,
        repetition_draw=repetition_draw,
        repetition_penalty=repetition_penalty,
        temperature=temperature,
        noise_std=noise_std,
        search_mode=search_mode,
        lookahead_depth=lookahead_depth,
        simulations_per_move=simulations_per_move,
        rollout_temperature=rollout_temperature,
        rollout_noise_std=rollout_noise_std,
        draw_penalty=draw_penalty,
        stalemate_extra_penalty=stalemate_extra_penalty,
        value_scale=value_scale,
        out_details=search_details,
    )
    if move is None:
        return False, color_to_move, {"reason": "no-legal-move", "q": q}

    piece, to_pos = move
    from_pos = Point2D(piece.position.x, piece.position.y)
    ok = board.move_piece(piece, Point2D(to_pos.x, to_pos.y))
    if not ok:
        return False, color_to_move, {"reason": "engine-rejected-move", "q": q}

    info = {
        "from": (from_pos.x, from_pos.y),
        "to": (to_pos.x, to_pos.y),
        "q": q,
        "rep": float(state_counts.get(board_state_key(board, not color_to_move), 0) + 1) if state_counts is not None else 1.0,
        "candidates": search_details.get("candidates", []),
        "selected": search_details.get("selected"),
    }
    return True, (not color_to_move), info


def play_self_game(
    model: ChessBrain,
    max_plies=None,
    epsilon: float = 0.10,
    device: str = "cpu",
    on_move: Optional[Callable[[ChessBoard, int, bool, Dict[str, object]], None]] = None,
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    move_temperature: float = 0.35,
    move_noise_std: float = 0.02,
    draw_penalty: float = -0.08,
    stalemate_extra_penalty: float = -0.04,
    material_target_weight: float = 0.35,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 12,
    rollout_temperature: float = 0.25,
    rollout_noise_std: float = 0.01,
    value_scale: float = 0.60,
):
    board = ChessBoard()
    color_to_move = True
    ply = 0
    trajectory: List[Dict[str, object]] = []
    state_counts: Dict[Tuple, int] = {}

    initial_key = board_state_key(board, color_to_move)
    state_counts[initial_key] = 1
    final_state = "ongoing"

    while True:
        if max_plies is not None and int(max_plies) > 0 and ply >= int(max_plies):
            final_state = "max_plies"
            break

        curr_key = board_state_key(board, color_to_move)
        if state_counts.get(curr_key, 0) >= repetition_draw:
            final_state = "repetition"
            break

        if _is_theoretical_draw(board):
            final_state = "theoretical_draw"
            break

        state = board.get_game_state(color_to_move)
        if state in ("checkmate", "stalemate"):
            final_state = state
            break

        board_x = board_to_tensor(board)
        player_id = player_to_id(color_to_move)
        curr_rep = state_counts.get(curr_key, 1)
        time_embd = time_encoding(ply, max_plies, repetition_count=curr_rep)

        moved, next_color, info = play_one_ai_move(
            model=model,
            board=board,
            color_to_move=color_to_move,
            ply=ply,
            max_plies=max_plies,
            epsilon=epsilon,
            device=device,
            state_counts=state_counts,
            repetition_draw=repetition_draw,
            repetition_penalty=repetition_penalty,
            temperature=move_temperature,
            noise_std=move_noise_std,
            search_mode=search_mode,
            lookahead_depth=lookahead_depth,
            simulations_per_move=simulations_per_move,
            rollout_temperature=rollout_temperature,
            rollout_noise_std=rollout_noise_std,
            draw_penalty=draw_penalty,
            stalemate_extra_penalty=stalemate_extra_penalty,
            value_scale=value_scale,
        )
        if not moved:
            final_state = "no-move"
            break

        trajectory.append(
            {
                "x": board_x,
                "player_id": player_id,
                "time_embd": time_embd,
                "color": color_to_move,
                "pred_q": info.get("q", 0.0),
                "repetition_count": float(curr_rep),
                "material_term": _material_target_component(board, color_to_move),
            }
        )

        if on_move is not None:
            on_move(board, ply, color_to_move, info)

        color_to_move = next_color
        ply += 1

        new_key = board_state_key(board, color_to_move)
        state_counts[new_key] = state_counts.get(new_key, 0) + 1

    white_result = 0.0
    draw_target = float(draw_penalty)
    if final_state == "stalemate":
        draw_target += float(stalemate_extra_penalty)

    if final_state == "checkmate":
        winner_is_white = not color_to_move
        white_result = 1.0 if winner_is_white else -1.0

    for sample in trajectory:
        if final_state == "checkmate":
            outcome = white_result if sample["color"] else -white_result
            shaped = (1.0 - material_target_weight) * outcome + material_target_weight * float(sample["material_term"])
            sample["target"] = float(max(-1.0, min(1.0, shaped)))
        else:
            shaped = (1.0 - material_target_weight) * draw_target + material_target_weight * float(sample["material_term"])
            sample["target"] = float(max(-1.0, min(1.0, shaped)))

    return {
        "trajectory": trajectory,
        "white_result": white_result,
        "plies": ply,
        "final_state": final_state,
    }


def play_model_match(
    white_model: ChessBrain,
    black_model: ChessBrain,
    max_plies=None,
    epsilon: float = 0.02,
    device: str = "cpu",
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    move_temperature: float = 0.05,
    move_noise_std: float = 0.0,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 8,
    rollout_temperature: float = 0.15,
    rollout_noise_std: float = 0.0,
    value_scale: float = 0.60,
) -> float:
    board = ChessBoard()
    color_to_move = True
    state_counts: Dict[Tuple, int] = {}
    state_counts[board_state_key(board, color_to_move)] = 1
    final_state = "ongoing"

    ply = 0
    while True:
        if max_plies is not None and int(max_plies) > 0 and ply >= int(max_plies):
            final_state = "max_plies"
            break

        if state_counts.get(board_state_key(board, color_to_move), 0) >= repetition_draw:
            final_state = "repetition"
            break

        if _is_theoretical_draw(board):
            final_state = "theoretical_draw"
            break

        state = board.get_game_state(color_to_move)
        if state in ("checkmate", "stalemate"):
            final_state = state
            break

        model = white_model if color_to_move else black_model
        moved, next_color, _ = play_one_ai_move(
            model=model,
            board=board,
            color_to_move=color_to_move,
            ply=ply,
            max_plies=max_plies,
            epsilon=epsilon,
            device=device,
            state_counts=state_counts,
            repetition_draw=repetition_draw,
            repetition_penalty=repetition_penalty,
            temperature=move_temperature,
            noise_std=move_noise_std,
            search_mode=search_mode,
            lookahead_depth=lookahead_depth,
            simulations_per_move=simulations_per_move,
            rollout_temperature=rollout_temperature,
            rollout_noise_std=rollout_noise_std,
            draw_penalty=-0.08,
            stalemate_extra_penalty=-0.04,
            value_scale=value_scale,
        )
        if not moved:
            final_state = "no-move"
            break
        color_to_move = next_color
        k = board_state_key(board, color_to_move)
        state_counts[k] = state_counts.get(k, 0) + 1
        ply += 1

    if final_state == "ongoing":
        final_state = "max_plies"

    if final_state != "checkmate":
        return 0.0

    winner_is_white = not color_to_move
    return 1.0 if winner_is_white else -1.0


def evaluate_candidate_vs_champion(
    candidate: ChessBrain,
    champion: ChessBrain,
    games: int = 10,
    max_plies: int = 220,
    device: str = "cpu",
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    arena_temperature: float = 0.05,
    arena_noise_std: float = 0.0,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 8,
    rollout_temperature: float = 0.15,
    rollout_noise_std: float = 0.0,
    value_scale: float = 0.60,
) -> Dict[str, float]:
    cand_points = 0.0
    cand_wins = 0
    draws = 0

    for g in range(games):
        if g % 2 == 0:
            result = play_model_match(
                candidate,
                champion,
                max_plies=max_plies,
                device=device,
                repetition_draw=repetition_draw,
                repetition_penalty=repetition_penalty,
                move_temperature=arena_temperature,
                move_noise_std=arena_noise_std,
                search_mode=search_mode,
                lookahead_depth=lookahead_depth,
                simulations_per_move=simulations_per_move,
                rollout_temperature=rollout_temperature,
                rollout_noise_std=rollout_noise_std,
                value_scale=value_scale,
            )
            if result > 0:
                cand_wins += 1
                cand_points += 1.0
            elif result == 0:
                draws += 1
                cand_points += 0.5
        else:
            result = play_model_match(
                champion,
                candidate,
                max_plies=max_plies,
                device=device,
                repetition_draw=repetition_draw,
                repetition_penalty=repetition_penalty,
                move_temperature=arena_temperature,
                move_noise_std=arena_noise_std,
                search_mode=search_mode,
                lookahead_depth=lookahead_depth,
                simulations_per_move=simulations_per_move,
                rollout_temperature=rollout_temperature,
                rollout_noise_std=rollout_noise_std,
                value_scale=value_scale,
            )
            if result < 0:
                cand_wins += 1
                cand_points += 1.0
            elif result == 0:
                draws += 1
                cand_points += 0.5

    win_rate = cand_points / float(max(1, games))
    return {
        "candidate_points": cand_points,
        "candidate_winrate": win_rate,
        "candidate_wins": float(cand_wins),
        "draws": float(draws),
        "games": float(games),
    }


def play_model_vs_material_game(
    model: ChessBrain,
    model_color: bool,
    max_plies=None,
    epsilon: float = 0.12,
    device: str = "cpu",
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    move_temperature: float = 0.35,
    move_noise_std: float = 0.02,
    draw_penalty: float = -0.08,
    stalemate_extra_penalty: float = -0.04,
    material_target_weight: float = 0.35,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 12,
    rollout_temperature: float = 0.25,
    rollout_noise_std: float = 0.01,
    value_scale: float = 0.60,
    on_move: Optional[Callable[[ChessBoard, int, bool, Dict[str, object]], None]] = None,
):
    board = ChessBoard()
    color_to_move = True
    ply = 0
    state_counts: Dict[Tuple, int] = {board_state_key(board, color_to_move): 1}
    trajectory: List[Dict[str, object]] = []
    final_state = "ongoing"

    while True:
        if max_plies is not None and int(max_plies) > 0 and ply >= int(max_plies):
            final_state = "max_plies"
            break

        curr_key = board_state_key(board, color_to_move)
        if state_counts.get(curr_key, 0) >= repetition_draw:
            final_state = "repetition"
            break
        if _is_theoretical_draw(board):
            final_state = "theoretical_draw"
            break

        state = board.get_game_state(color_to_move)
        if state in ("checkmate", "stalemate"):
            final_state = state
            break

        if color_to_move == model_color:
            curr_rep = state_counts.get(curr_key, 1)
            board_x = board_to_tensor(board)
            player_id = player_to_id(color_to_move)
            time_embd = time_encoding(ply, max_plies, repetition_count=curr_rep)

            moved, next_color, info = play_one_ai_move(
                model=model,
                board=board,
                color_to_move=color_to_move,
                ply=ply,
                max_plies=max_plies,
                epsilon=epsilon,
                device=device,
                state_counts=state_counts,
                repetition_draw=repetition_draw,
                repetition_penalty=repetition_penalty,
                temperature=move_temperature,
                noise_std=move_noise_std,
                search_mode=search_mode,
                lookahead_depth=lookahead_depth,
                simulations_per_move=simulations_per_move,
                rollout_temperature=rollout_temperature,
                rollout_noise_std=rollout_noise_std,
                draw_penalty=draw_penalty,
                stalemate_extra_penalty=stalemate_extra_penalty,
                value_scale=value_scale,
            )
            if not moved:
                final_state = "no-move"
                break

            trajectory.append(
                {
                    "x": board_x,
                    "player_id": player_id,
                    "time_embd": time_embd,
                    "color": color_to_move,
                    "pred_q": info.get("q", 0.0),
                    "repetition_count": float(curr_rep),
                    "material_term": _material_target_component(board, model_color),
                }
            )
        else:
            moved, next_color, info = play_material_bot_move(board, color_to_move)
            if not moved:
                final_state = "no-move"
                break

        if on_move is not None:
            on_move(board, ply, color_to_move, info)

        color_to_move = next_color
        ply += 1
        nk = board_state_key(board, color_to_move)
        state_counts[nk] = state_counts.get(nk, 0) + 1

    if final_state == "checkmate":
        winner_is_white = not color_to_move
        model_won = winner_is_white if model_color else (not winner_is_white)
        model_result = 1.0 if model_won else -1.0
    else:
        model_result = float(draw_penalty)
        if final_state == "stalemate":
            model_result += float(stalemate_extra_penalty)

    for sample in trajectory:
        shaped = (1.0 - material_target_weight) * model_result + material_target_weight * float(sample["material_term"])
        sample["target"] = float(max(-1.0, min(1.0, shaped)))

    return {
        "trajectory": trajectory,
        "model_result": model_result,
        "plies": ply,
        "final_state": final_state,
        "model_color": model_color,
    }


def evaluate_model_vs_material_bot(
    model: ChessBrain,
    games: int = 10,
    max_plies=None,
    device: str = "cpu",
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    arena_temperature: float = 0.05,
    arena_noise_std: float = 0.0,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 8,
    rollout_temperature: float = 0.15,
    rollout_noise_std: float = 0.0,
    value_scale: float = 0.60,
) -> Dict[str, float]:
    points = 0.0
    wins = 0
    draws = 0

    for g in range(games):
        model_color = (g % 2 == 0)
        game = play_model_vs_material_game(
            model=model,
            model_color=model_color,
            max_plies=max_plies,
            epsilon=0.0,
            device=device,
            repetition_draw=repetition_draw,
            repetition_penalty=repetition_penalty,
            move_temperature=arena_temperature,
            move_noise_std=arena_noise_std,
            search_mode=search_mode,
            lookahead_depth=lookahead_depth,
            simulations_per_move=simulations_per_move,
            rollout_temperature=rollout_temperature,
            rollout_noise_std=rollout_noise_std,
            value_scale=value_scale,
        )
        if game["model_result"] > 0:
            wins += 1
            points += 1.0
        elif game["model_result"] == 0:
            draws += 1
            points += 0.5

    return {
        "model_points": points,
        "model_winrate": points / float(max(1, games)),
        "model_wins": float(wins),
        "draws": float(draws),
        "games": float(games),
    }
