import copy
import os
import random
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from chess_checkpoint import save_checkpoint
from chess_model import ChessBrain
from chess_play import (
    evaluate_candidate_vs_champion,
    evaluate_model_vs_material_bot,
    play_model_vs_material_game,
    play_self_game,
)


def _get_checkpoint_paths(checkpoint_root: str):
    root = checkpoint_root or "checkpoints"
    active_dir = os.path.join(root, "active")
    os.makedirs(active_dir, exist_ok=True)
    return {
        "root": root,
        "active_dir": active_dir,
        "bootstrap": os.path.join(active_dir, "bootstrap_latest.pt"),
        "champion": os.path.join(active_dir, "champion_latest.pt"),
    }


def train(
    games: int = 16,
    max_plies=None,
    batch_size: int = 64,
    epochs_per_round: int = 2,
    lr: float = 1e-3,
    epsilon: float = 0.15,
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
    device: str = "cpu",
    checkpoint_path: Optional[str] = None,
    on_progress: Optional[Callable[[Dict[str, object]], None]] = None,
):
    model = ChessBrain().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    replay: List[Dict[str, object]] = []
    history: List[Dict[str, float]] = []

    for g in range(games):
        def _on_move(board, ply, color_to_move, info):
            if on_progress is not None:
                on_progress(
                    {
                        "type": "move",
                        "mode": "train",
                        "actor": "model",
                        "game": g + 1,
                        "games": games,
                        "ply": ply,
                        "color": "white" if color_to_move else "black",
                        "from": info.get("from"),
                        "to": info.get("to"),
                        "q": float(info.get("q", 0.0)),
                        "rep": float(info.get("rep", 1.0)),
                        "candidates": info.get("candidates", []),
                        "selected": info.get("selected"),
                    }
                )

        episode = play_self_game(
            model=model,
            max_plies=max_plies,
            epsilon=max(0.03, epsilon * (0.985 ** g)),
            device=device,
            on_move=_on_move,
            repetition_draw=repetition_draw,
            repetition_penalty=repetition_penalty,
            move_temperature=move_temperature,
            move_noise_std=move_noise_std,
            draw_penalty=draw_penalty,
            stalemate_extra_penalty=stalemate_extra_penalty,
            material_target_weight=material_target_weight,
            search_mode=search_mode,
            lookahead_depth=lookahead_depth,
            simulations_per_move=simulations_per_move,
            rollout_temperature=rollout_temperature,
            rollout_noise_std=rollout_noise_std,
            value_scale=value_scale,
        )
        replay.extend(episode["trajectory"])

        if len(replay) < batch_size:
            print(f"game {g+1}/{games}: warmup, replay={len(replay)}")
            continue

        model.train()
        last_loss = 0.0
        for _ in range(epochs_per_round):
            random.shuffle(replay)
            for i in range(0, len(replay), batch_size):
                batch = replay[i:i + batch_size]
                if len(batch) < 2:
                    continue

                x = torch.stack([s["x"] for s in batch]).to(device)
                p = torch.tensor([s["player_id"] for s in batch], dtype=torch.long, device=device)
                t = torch.stack([s["time_embd"] for s in batch]).to(device)
                y = torch.tensor([s["target"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)

                pred = model(x, p, t)
                loss = loss_fn(pred, y)
                last_loss = float(loss.item())

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        metric = {
            "game": float(g + 1),
            "loss": last_loss,
            "replay_size": float(len(replay)),
            "white_result": float(episode["white_result"]),
            "plies": float(episode["plies"]),
        }
        history.append(metric)

        if on_progress is not None:
            on_progress(
                {
                    "type": "train_game",
                    "game": g + 1,
                    "games": games,
                    "metric": metric,
                    "final_state": episode["final_state"],
                }
            )

        if checkpoint_path:
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                history=history,
                extra={"last_game": g + 1, "mode": "train"},
            )

        print(
            f"game {g+1}/{games} | final={episode['final_state']} | "
            f"result_white={episode['white_result']:+.1f} | replay={len(replay)} | loss={last_loss:.5f}"
        )

    return {
        "model": model,
        "history": history,
    }


def train_with_selection(
    rounds: int = 6,
    games_per_round: int = 10,
    max_plies=None,
    batch_size: int = 64,
    epochs_per_round: int = 2,
    lr: float = 1e-3,
    epsilon: float = 0.15,
    repetition_draw: int = 3,
    repetition_penalty: float = 0.35,
    move_temperature: float = 0.35,
    move_noise_std: float = 0.02,
    arena_temperature: float = 0.05,
    arena_noise_std: float = 0.0,
    draw_penalty: float = -0.08,
    stalemate_extra_penalty: float = -0.04,
    material_target_weight: float = 0.35,
    search_mode: str = "mcts",
    lookahead_depth: int = 10,
    simulations_per_move: int = 12,
    rollout_temperature: float = 0.25,
    rollout_noise_std: float = 0.01,
    value_scale: float = 0.60,
    enable_bootstrap: bool = True,
    bootstrap_rounds: int = 8,
    bootstrap_games_per_round: int = 12,
    bootstrap_eval_games: int = 12,
    bootstrap_target_winrate: float = 0.60,
    arena_games: int = 8,
    accept_threshold: float = 0.55,
    device: str = "cpu",
    checkpoint_dir: str = "checkpoints",
    on_progress: Optional[Callable[[Dict[str, object]], None]] = None,
):
    ckpt = _get_checkpoint_paths(checkpoint_dir)
    champion = ChessBrain().to(device)
    all_history: List[Dict[str, float]] = []

    if enable_bootstrap:
        for br in range(bootstrap_rounds):
            candidate = copy.deepcopy(champion).to(device)
            optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=1e-4)
            loss_fn = nn.SmoothL1Loss()
            replay: List[Dict[str, object]] = []
            last_loss = 0.0

            for g in range(bootstrap_games_per_round):
                model_color = ((br + g) % 2 == 0)

                def _on_bootstrap_move(board, ply, color_to_move, info):
                    if on_progress is not None:
                        actor = "model" if color_to_move == model_color else "bot"
                        on_progress(
                            {
                                "type": "move",
                                "mode": "bootstrap",
                                "actor": actor,
                                "round": br + 1,
                                "rounds": bootstrap_rounds,
                                "game": g + 1,
                                "games_per_round": bootstrap_games_per_round,
                                "ply": ply,
                                "color": "white" if color_to_move else "black",
                                "from": info.get("from"),
                                "to": info.get("to"),
                                "q": float(info.get("q", 0.0)),
                                "rep": float(info.get("rep", 1.0)),
                                "candidates": info.get("candidates", []),
                                "selected": info.get("selected"),
                            }
                        )

                episode = play_model_vs_material_game(
                    model=candidate,
                    model_color=model_color,
                    max_plies=max_plies,
                    epsilon=max(0.03, epsilon * (0.995 ** (br * bootstrap_games_per_round + g))),
                    device=device,
                    repetition_draw=repetition_draw,
                    repetition_penalty=repetition_penalty,
                    move_temperature=move_temperature,
                    move_noise_std=move_noise_std,
                    draw_penalty=draw_penalty,
                    stalemate_extra_penalty=stalemate_extra_penalty,
                    material_target_weight=material_target_weight,
                    search_mode=search_mode,
                    lookahead_depth=lookahead_depth,
                    simulations_per_move=simulations_per_move,
                    rollout_temperature=rollout_temperature,
                    rollout_noise_std=rollout_noise_std,
                    value_scale=value_scale,
                    on_move=_on_bootstrap_move,
                )
                replay.extend(episode["trajectory"])

                if len(replay) >= batch_size:
                    candidate.train()
                    for _ in range(epochs_per_round):
                        random.shuffle(replay)
                        for i in range(0, len(replay), batch_size):
                            batch = replay[i:i + batch_size]
                            if len(batch) < 2:
                                continue

                            x = torch.stack([s["x"] for s in batch]).to(device)
                            p = torch.tensor([s["player_id"] for s in batch], dtype=torch.long, device=device)
                            t = torch.stack([s["time_embd"] for s in batch]).to(device)
                            y = torch.tensor([s["target"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)

                            pred = candidate(x, p, t)
                            loss = loss_fn(pred, y)
                            last_loss = float(loss.item())

                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
                            optimizer.step()

                if on_progress is not None:
                    on_progress(
                        {
                            "type": "bootstrap_game",
                            "round": br + 1,
                            "rounds": bootstrap_rounds,
                            "game": g + 1,
                            "games_per_round": bootstrap_games_per_round,
                            "loss": last_loss,
                            "replay_size": len(replay),
                            "model_result": float(episode["model_result"]),
                            "final_state": episode["final_state"],
                        }
                    )

            bot_eval = evaluate_model_vs_material_bot(
                candidate,
                games=bootstrap_eval_games,
                max_plies=max_plies,
                device=device,
                repetition_draw=repetition_draw,
                repetition_penalty=repetition_penalty,
                arena_temperature=arena_temperature,
                arena_noise_std=arena_noise_std,
                search_mode=search_mode,
                lookahead_depth=lookahead_depth,
                simulations_per_move=max(4, simulations_per_move // 2),
                rollout_temperature=max(0.05, rollout_temperature * 0.8),
                rollout_noise_std=rollout_noise_std,
                value_scale=value_scale,
            )

            champion = copy.deepcopy(candidate).to(device)
            passed = bot_eval["model_winrate"] >= bootstrap_target_winrate

            bootstrap_path = ckpt["bootstrap"]
            save_checkpoint(
                bootstrap_path,
                champion,
                optimizer=None,
                history=all_history,
                extra={
                    "bootstrap_round": br + 1,
                    "bot_eval": bot_eval,
                    "passed": passed,
                },
            )

            if on_progress is not None:
                on_progress(
                    {
                        "type": "bootstrap_round_end",
                        "round": br + 1,
                        "rounds": bootstrap_rounds,
                        "bot_eval": bot_eval,
                        "passed": passed,
                        "checkpoint": bootstrap_path,
                        "loss": last_loss,
                    }
                )

            print(
                f"bootstrap {br+1}/{bootstrap_rounds} | loss={last_loss:.5f} | "
                f"bot_winrate={bot_eval['model_winrate']:.3f} | passed={passed}"
            )

            if passed:
                break

    for r in range(rounds):
        candidate = copy.deepcopy(champion).to(device)
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()
        replay: List[Dict[str, object]] = []
        last_loss = 0.0

        for g in range(games_per_round):
            def _on_move(board, ply, color_to_move, info):
                if on_progress is not None:
                    on_progress(
                        {
                            "type": "move",
                            "mode": "selection",
                            "actor": "model",
                            "round": r + 1,
                            "rounds": rounds,
                            "game": g + 1,
                            "games_per_round": games_per_round,
                            "ply": ply,
                            "color": "white" if color_to_move else "black",
                            "from": info.get("from"),
                            "to": info.get("to"),
                            "q": float(info.get("q", 0.0)),
                            "rep": float(info.get("rep", 1.0)),
                            "candidates": info.get("candidates", []),
                            "selected": info.get("selected"),
                        }
                    )

            episode = play_self_game(
                model=candidate,
                max_plies=max_plies,
                epsilon=max(0.03, epsilon * (0.99 ** (r * games_per_round + g))),
                device=device,
                on_move=_on_move,
                repetition_draw=repetition_draw,
                repetition_penalty=repetition_penalty,
                move_temperature=move_temperature,
                move_noise_std=move_noise_std,
                draw_penalty=draw_penalty,
                stalemate_extra_penalty=stalemate_extra_penalty,
                material_target_weight=material_target_weight,
                search_mode=search_mode,
                lookahead_depth=lookahead_depth,
                simulations_per_move=simulations_per_move,
                rollout_temperature=rollout_temperature,
                rollout_noise_std=rollout_noise_std,
                value_scale=value_scale,
            )
            replay.extend(episode["trajectory"])

            if len(replay) >= batch_size:
                candidate.train()
                for _ in range(epochs_per_round):
                    random.shuffle(replay)
                    for i in range(0, len(replay), batch_size):
                        batch = replay[i:i + batch_size]
                        if len(batch) < 2:
                            continue

                        x = torch.stack([s["x"] for s in batch]).to(device)
                        p = torch.tensor([s["player_id"] for s in batch], dtype=torch.long, device=device)
                        t = torch.stack([s["time_embd"] for s in batch]).to(device)
                        y = torch.tensor([s["target"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)

                        pred = candidate(x, p, t)
                        loss = loss_fn(pred, y)
                        last_loss = float(loss.item())

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
                        optimizer.step()

            if on_progress is not None:
                on_progress(
                    {
                        "type": "round_game",
                        "round": r + 1,
                        "rounds": rounds,
                        "game": g + 1,
                        "games_per_round": games_per_round,
                        "loss": last_loss,
                        "replay_size": len(replay),
                        "white_result": episode["white_result"],
                        "final_state": episode["final_state"],
                    }
                )

        arena = evaluate_candidate_vs_champion(
            candidate,
            champion,
            games=arena_games,
            max_plies=max_plies,
            device=device,
            repetition_draw=repetition_draw,
            repetition_penalty=repetition_penalty,
            arena_temperature=arena_temperature,
            arena_noise_std=arena_noise_std,
            search_mode=search_mode,
            lookahead_depth=lookahead_depth,
            simulations_per_move=max(4, simulations_per_move // 2),
            rollout_temperature=max(0.05, rollout_temperature * 0.8),
            rollout_noise_std=rollout_noise_std,
            value_scale=value_scale,
        )
        accepted = arena["candidate_winrate"] >= accept_threshold
        if accepted:
            champion = copy.deepcopy(candidate).to(device)

        round_metric = {
            "round": float(r + 1),
            "loss": float(last_loss),
            "candidate_winrate": float(arena["candidate_winrate"]),
            "accepted": 1.0 if accepted else 0.0,
        }
        all_history.append(round_metric)

        champion_path = ckpt["champion"]
        save_checkpoint(
            champion_path,
            champion,
            optimizer=None,
            history=all_history,
            extra={
                "round": r + 1,
                "accepted": accepted,
                "arena": arena,
            },
        )

        if on_progress is not None:
            on_progress(
                {
                    "type": "round_end",
                    "round": r + 1,
                    "rounds": rounds,
                    "arena": arena,
                    "accepted": accepted,
                    "checkpoint": champion_path,
                    "loss": last_loss,
                }
            )

        print(
            f"round {r+1}/{rounds} | loss={last_loss:.5f} | "
            f"arena_winrate={arena['candidate_winrate']:.3f} | accepted={accepted}"
        )

    return {
        "model": champion,
        "history": all_history,
        "checkpoint": ckpt["champion"],
    }
