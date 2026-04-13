import os
from typing import Dict, List, Optional

import torch

from chess_model import ChessBrain


def save_checkpoint(
    path: str,
    model: ChessBrain,
    optimizer: Optional[torch.optim.Optimizer] = None,
    history: Optional[List[Dict[str, float]]] = None,
    extra: Optional[Dict[str, object]] = None,
):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_config": {
            "n_pieces": 15,
            "n_embd": model.n_embd,
        },
        "history": history or [],
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str, device: str = "cpu") -> Dict[str, object]:
    payload = torch.load(path, map_location=device)
    cfg = payload.get("model_config", {})
    model = ChessBrain(
        n_pieces=cfg.get("n_pieces", 15),
        n_embd=cfg.get("n_embd", 16),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    return {
        "model": model,
        "history": payload.get("history", []),
        "extra": payload.get("extra", {}),
        "optimizer_state": payload.get("optimizer_state"),
    }
