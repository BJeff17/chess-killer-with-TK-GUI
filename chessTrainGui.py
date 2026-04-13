import copy
import queue
import threading
import tkinter as tk
from tkinter import ttk

from chessEngine import ChessBoard, Point2D
from chessBrain import train_with_selection


PIECE_SYMBOLS = {
    ("Pawn", True): "♙", ("Pawn", False): "♟",
    ("Queen", True): "♕", ("Queen", False): "♛",
    ("Rook", True): "♖", ("Rook", False): "♜",
    ("Bishop", True): "♗", ("Bishop", False): "♝",
    ("Knight", True): "♘", ("Knight", False): "♞",
    ("King", True): "♔", ("King", False): "♚",
}

BOARD_SIZE = 8
CELL_SIZE = 42
COLOR_LIGHT = "#F0D9B5"
COLOR_DARK = "#B58863"
COLOR_LAST = "#F6F669"


class TrainDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Chess Training Dashboard")
        self.root.geometry("1320x760")
        self.root.configure(bg="#1f2329")

        self.msg_queue: queue.Queue = queue.Queue()
        self.training_thread = None
        self.preview_board = ChessBoard()
        self.preview_last_from = None
        self.preview_last_to = None
        self.preview_game_key = None

        self.loss_points = []
        self.winrate_points = []
        self.accept_points = []
        self.candidate_window = None
        self.candidate_inner = None
        self.candidate_canvas = None
        self.candidate_status_var = None

        self._build_ui()
        self.root.after(100, self._drain_queue)

    def _build_ui(self):
        self.vars = {
            "rounds": tk.IntVar(value=8),
            "games": tk.IntVar(value=10),
            "arena": tk.IntVar(value=8),
            "max_plies": tk.IntVar(value=0),
            "batch": tk.IntVar(value=64),
            "epochs": tk.IntVar(value=2),
            "lr": tk.DoubleVar(value=1e-3),
            "eps": tk.DoubleVar(value=0.15),
            "threshold": tk.DoubleVar(value=0.55),
            "repeat_draw": tk.IntVar(value=3),
            "repeat_penalty": tk.DoubleVar(value=0.35),
            "move_temp": tk.DoubleVar(value=0.35),
            "move_noise": tk.DoubleVar(value=0.02),
            "arena_temp": tk.DoubleVar(value=0.05),
            "arena_noise": tk.DoubleVar(value=0.0),
            "draw_penalty": tk.DoubleVar(value=-0.08),
            "stalemate_penalty": tk.DoubleVar(value=-0.04),
            "material_weight": tk.DoubleVar(value=0.35),
            "search_mode": tk.StringVar(value="mcts"),
            "lookahead_depth": tk.IntVar(value=10),
            "sims_per_move": tk.IntVar(value=12),
            "rollout_temp": tk.DoubleVar(value=0.25),
            "rollout_noise": tk.DoubleVar(value=0.01),
            "value_scale": tk.DoubleVar(value=0.60),
            "bootstrap_on": tk.BooleanVar(value=True),
            "bootstrap_rounds": tk.IntVar(value=8),
            "bootstrap_games": tk.IntVar(value=12),
            "bootstrap_eval": tk.IntVar(value=12),
            "bootstrap_target": tk.DoubleVar(value=0.60),
            "ckpt": tk.StringVar(value="checkpoints"),
        }

        self.main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashwidth=6, bg="#1f2329")
        self.main_pane.pack(fill="both", expand=True, padx=10, pady=10)

        left = tk.Frame(self.main_pane, bg="#1f2329")
        right = tk.Frame(self.main_pane, bg="#1f2329")
        self.main_pane.add(left, minsize=520)
        self.main_pane.add(right, minsize=620)

        tk.Label(left, text="Live Chess Board", fg="#d8dee9", bg="#1f2329", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.board_canvas = tk.Canvas(
            left,
            width=BOARD_SIZE * CELL_SIZE,
            height=BOARD_SIZE * CELL_SIZE,
            bg="#1f2329",
            highlightthickness=0,
        )
        self.board_canvas.pack(anchor="w", pady=(8, 8))

        self.open_candidates_btn = ttk.Button(
            left,
            text="Open Candidate Boards",
            command=self._ensure_candidate_window,
        )
        self.open_candidates_btn.pack(anchor="w", pady=(0, 8))

        moves_frame = tk.Frame(left, bg="#1f2329")
        moves_frame.pack(fill="both", expand=True)
        tk.Label(moves_frame, text="Moves", fg="#d8dee9", bg="#1f2329", anchor="w").pack(anchor="w")
        self.moves_text = tk.Text(moves_frame, height=14, bg="#2e3440", fg="#eceff4", insertbackground="#eceff4", relief="flat")
        moves_scroll = tk.Scrollbar(moves_frame, command=self.moves_text.yview)
        self.moves_text.configure(yscrollcommand=moves_scroll.set)
        self.moves_text.pack(side="left", fill="both", expand=True)
        moves_scroll.pack(side="right", fill="y")

        calc_frame = tk.Frame(left, bg="#1f2329")
        calc_frame.pack(fill="both", expand=True, pady=(8, 0))
        tk.Label(calc_frame, text="Calculated Moves (Current Search)", fg="#d8dee9", bg="#1f2329", anchor="w").pack(anchor="w")
        self.calc_text = tk.Text(calc_frame, height=14, bg="#2e3440", fg="#eceff4", insertbackground="#eceff4", relief="flat")
        calc_scroll = tk.Scrollbar(calc_frame, command=self.calc_text.yview)
        self.calc_text.configure(yscrollcommand=calc_scroll.set)
        self.calc_text.pack(side="left", fill="both", expand=True)
        calc_scroll.pack(side="right", fill="y")

        self.status_var = tk.StringVar(value="Idle")
        tk.Label(left, textvariable=self.status_var, fg="#88c0d0", bg="#1f2329", anchor="w").pack(fill="x", pady=(8, 4))

        # Right panel: scrollable metrics and controls.
        metrics_canvas = tk.Canvas(right, bg="#1f2329", highlightthickness=0)
        metrics_scroll = tk.Scrollbar(right, orient="vertical", command=metrics_canvas.yview)
        metrics_canvas.configure(yscrollcommand=metrics_scroll.set)
        metrics_scroll.pack(side="right", fill="y")
        metrics_canvas.pack(side="left", fill="both", expand=True)

        self.metrics_inner = tk.Frame(metrics_canvas, bg="#1f2329")
        self.metrics_window = metrics_canvas.create_window((0, 0), window=self.metrics_inner, anchor="nw")

        def _sync_metrics_region(_evt=None):
            metrics_canvas.configure(scrollregion=metrics_canvas.bbox("all"))

        def _sync_metrics_width(evt):
            metrics_canvas.itemconfigure(self.metrics_window, width=evt.width)

        self.metrics_inner.bind("<Configure>", _sync_metrics_region)
        metrics_canvas.bind("<Configure>", _sync_metrics_width)

        controls = tk.Frame(self.metrics_inner, bg="#1f2329")
        controls.pack(fill="x", pady=(0, 8))
        tk.Label(controls, text="Training Controls", fg="#d8dee9", bg="#1f2329", font=("Helvetica", 12, "bold")).pack(anchor="w", pady=(0, 6))

        grid = tk.Frame(controls, bg="#1f2329")
        grid.pack(fill="x")
        fields = [
            ("Rounds", "rounds"),
            ("Games/Round", "games"),
            ("Arena Games", "arena"),
            ("Max Plies (0=unlimited)", "max_plies"),
            ("Batch", "batch"),
            ("Epochs", "epochs"),
            ("LR", "lr"),
            ("Epsilon", "eps"),
            ("Accept Threshold", "threshold"),
            ("Repeat Draw", "repeat_draw"),
            ("Repeat Penalty", "repeat_penalty"),
            ("Move Temp", "move_temp"),
            ("Move Noise", "move_noise"),
            ("Arena Temp", "arena_temp"),
            ("Arena Noise", "arena_noise"),
            ("Draw Penalty", "draw_penalty"),
            ("Stalemate Extra", "stalemate_penalty"),
            ("Material Weight", "material_weight"),
            ("Lookahead Depth", "lookahead_depth"),
            ("Sims/Move", "sims_per_move"),
            ("Rollout Temp", "rollout_temp"),
            ("Rollout Noise", "rollout_noise"),
            ("Value Scale", "value_scale"),
            ("Bootstrap Rounds", "bootstrap_rounds"),
            ("Bootstrap Games", "bootstrap_games"),
            ("Bootstrap Eval", "bootstrap_eval"),
            ("Bootstrap Target", "bootstrap_target"),
        ]
        for idx, (label, key) in enumerate(fields):
            tk.Label(grid, text=label, fg="#d8dee9", bg="#1f2329", anchor="w").grid(row=idx // 3, column=(idx % 3) * 2, padx=(0, 6), pady=3, sticky="w")
            tk.Entry(grid, textvariable=self.vars[key], width=10).grid(row=idx // 3, column=(idx % 3) * 2 + 1, padx=(0, 14), pady=3)

        ckpt_row = len(fields) // 3 + 1
        tk.Label(grid, text="Checkpoint Dir", fg="#d8dee9", bg="#1f2329", anchor="w").grid(row=ckpt_row, column=0, padx=(0, 6), pady=4, sticky="w")
        tk.Entry(grid, textvariable=self.vars["ckpt"], width=36).grid(row=ckpt_row, column=1, columnspan=3, sticky="w")

        tk.Checkbutton(
            grid,
            text="Bootstrap vs material bot before self-play",
            variable=self.vars["bootstrap_on"],
            bg="#1f2329",
            fg="#d8dee9",
            activebackground="#1f2329",
            activeforeground="#d8dee9",
            selectcolor="#2e3440",
        ).grid(row=ckpt_row + 1, column=0, columnspan=4, sticky="w", pady=(4, 0))

        tk.Label(grid, text="Search Mode", fg="#d8dee9", bg="#1f2329", anchor="w").grid(row=ckpt_row + 2, column=0, padx=(0, 6), pady=4, sticky="w")
        mode_box = ttk.Combobox(grid, textvariable=self.vars["search_mode"], values=["mcts", "oneply"], width=12, state="readonly")
        mode_box.grid(row=ckpt_row + 2, column=1, sticky="w")

        self.start_btn = ttk.Button(controls, text="Start Training", command=self.start_training)
        self.start_btn.pack(anchor="w", pady=(8, 0))

        self.loss_canvas = tk.Canvas(self.metrics_inner, bg="#2b303b", highlightthickness=0, height=180)
        self.loss_canvas.pack(fill="x", pady=(0, 8))

        self.win_canvas = tk.Canvas(self.metrics_inner, bg="#2b303b", highlightthickness=0, height=180)
        self.win_canvas.pack(fill="x", pady=(0, 8))

        self.accept_canvas = tk.Canvas(self.metrics_inner, bg="#2b303b", highlightthickness=0, height=120)
        self.accept_canvas.pack(fill="x", pady=(0, 8))

        log_frame = tk.Frame(self.metrics_inner, bg="#1f2329")
        log_frame.pack(fill="both", expand=True)
        tk.Label(log_frame, text="Training Log", fg="#d8dee9", bg="#1f2329", anchor="w").pack(anchor="w")
        self.log_text = tk.Text(log_frame, height=14, bg="#2e3440", fg="#eceff4", insertbackground="#eceff4", relief="flat")
        log_scroll = tk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        self._draw_preview_board()

    def _log(self, text: str):
        self.log_text.insert("end", text + "\n")
        # Keep the widget responsive during long runs.
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > 2500:
            self.log_text.delete("1.0", "400.0")
        self.log_text.see("end")

    def _sq_name(self, coord):
        if coord is None:
            return "??"
        x, y = coord
        file_char = chr(ord("a") + int(x))
        rank_char = str(int(y) + 1)
        return f"{file_char}{rank_char}"

    def _to_preview_pixel(self, pos: Point2D):
        col = pos.x
        row = BOARD_SIZE - 1 - pos.y
        return col * CELL_SIZE, row * CELL_SIZE

    def _to_pixel_with_cell(self, pos: Point2D, cell_size: int):
        col = pos.x
        row = BOARD_SIZE - 1 - pos.y
        return col * cell_size, row * cell_size

    def _draw_board_on_canvas(self, canvas, board: ChessBoard, cell_size: int, highlight_to=None, highlight_squares=None):
        canvas.delete("all")
        hs = set(highlight_squares or [])
        if highlight_to is not None:
            hs.add((int(highlight_to[0]), int(highlight_to[1])))
        for x in range(BOARD_SIZE):
            for y in range(BOARD_SIZE):
                pos = Point2D(x, y)
                px, py = self._to_pixel_with_cell(pos, cell_size)
                x2, y2 = px + cell_size, py + cell_size

                is_light = (x + y) % 2 == 0
                color = COLOR_LIGHT if is_light else COLOR_DARK
                if (x, y) in hs:
                    color = COLOR_LAST

                canvas.create_rectangle(px, py, x2, y2, fill=color, outline="")
                piece = board[pos]()
                if piece is None:
                    continue

                symbol = PIECE_SYMBOLS.get((piece.name, piece.color), "?")
                text_color = "#F5F5F5" if piece.color else "#111111"
                cx = px + cell_size // 2
                cy = py + cell_size // 2
                canvas.create_text(
                    cx,
                    cy,
                    text=symbol,
                    fill=text_color,
                    font=("Helvetica", max(8, int(cell_size * 0.62))),
                )

    def _close_candidate_window(self):
        if self.candidate_window is not None:
            self.candidate_window.destroy()
        self.candidate_window = None
        self.candidate_inner = None
        self.candidate_canvas = None

    def _ensure_candidate_window(self):
        if self.candidate_window is not None and self.candidate_window.winfo_exists():
            self.candidate_window.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Candidate Boards")
        win.geometry("880x760")
        win.configure(bg="#1f2329")
        win.protocol("WM_DELETE_WINDOW", self._close_candidate_window)

        holder = tk.Frame(win, bg="#1f2329")
        holder.pack(fill="both", expand=True, padx=10, pady=10)

        self.candidate_status_var = tk.StringVar(value="Waiting for model search candidates...")
        tk.Label(
            holder,
            textvariable=self.candidate_status_var,
            fg="#88c0d0",
            bg="#1f2329",
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        canvas = tk.Canvas(holder, bg="#1f2329", highlightthickness=0)
        scroll = tk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg="#1f2329")
        inner_window = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _sync_region(_evt=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _sync_width(evt):
            canvas.itemconfigure(inner_window, width=evt.width)

        inner.bind("<Configure>", _sync_region)
        canvas.bind("<Configure>", _sync_width)

        self.candidate_window = win
        self.candidate_canvas = canvas
        self.candidate_inner = inner

    def _render_candidate_boards(self, candidates, base_board: ChessBoard):
        self._ensure_candidate_window()
        if self.candidate_inner is None:
            return

        if self.candidate_status_var is not None:
            self.candidate_status_var.set(f"Last model search: {len(candidates)} candidate moves")

        for child in self.candidate_inner.winfo_children():
            child.destroy()

        if not candidates:
            tk.Label(
                self.candidate_inner,
                text="No candidates available yet.",
                fg="#d8dee9",
                bg="#1f2329",
                anchor="w",
            ).pack(anchor="w")
            return

        max_show = 12
        mini_cell = 22
        board_px = BOARD_SIZE * mini_cell

        for idx, cand in enumerate(candidates[:max_show], start=1):
            line = tk.Frame(self.candidate_inner, bg="#1f2329")
            line.grid(row=(idx - 1) // 2, column=(idx - 1) % 2, padx=6, pady=6, sticky="nw")

            src = cand.get("from")
            dst = cand.get("to")
            score = float(cand.get("score", 0.0))
            ssrc = self._sq_name(src)
            sdst = self._sq_name(dst)

            tk.Label(
                line,
                text=f"{idx:02d}. {ssrc}->{sdst}  score={score:+.4f}",
                fg="#d8dee9",
                bg="#1f2329",
                anchor="w",
            ).pack(anchor="w")

            c = tk.Canvas(line, width=board_px, height=board_px, bg="#1f2329", highlightthickness=0)
            c.pack(anchor="w", pady=(2, 0))

            b = copy.deepcopy(base_board)
            if src is not None and dst is not None:
                from_pos = Point2D(int(src[0]), int(src[1]))
                to_pos = Point2D(int(dst[0]), int(dst[1]))
                p = b[from_pos]()
                if p is not None:
                    b.move_piece(p, to_pos)

            self._draw_board_on_canvas(c, b, mini_cell, highlight_to=dst)

    def _draw_preview_board(self):
        self._draw_board_on_canvas(
            self.board_canvas,
            self.preview_board,
            CELL_SIZE,
            highlight_squares=[s for s in [self.preview_last_from, self.preview_last_to] if s is not None],
        )

    def _apply_preview_move(self, event):
        game_key = (
            event.get("mode", "?"),
            event.get("round", 0),
            event.get("game", 0),
        )

        if self.preview_game_key != game_key or int(event.get("ply", 0)) == 0:
            self.preview_board = ChessBoard()
            self.preview_last_from = None
            self.preview_last_to = None
            self.preview_game_key = game_key
            self.moves_text.delete("1.0", "end")

        src = event.get("from")
        dst = event.get("to")
        if src is None or dst is None:
            return

        from_pos = Point2D(int(src[0]), int(src[1]))
        to_pos = Point2D(int(dst[0]), int(dst[1]))
        piece = self.preview_board[from_pos]()
        if piece is None:
            return

        moved = self.preview_board.move_piece(piece, to_pos)
        if moved:
            self.preview_last_from = (from_pos.x, from_pos.y)
            self.preview_last_to = (to_pos.x, to_pos.y)
            self._draw_preview_board()

    def start_training(self):
        if self.training_thread is not None and self.training_thread.is_alive():
            self._log("Training already running.")
            return

        self.loss_points.clear()
        self.winrate_points.clear()
        self.accept_points.clear()
        self.preview_board = ChessBoard()
        self.preview_last_from = None
        self.preview_last_to = None
        self.preview_game_key = None
        self.moves_text.delete("1.0", "end")
        self.calc_text.delete("1.0", "end")
        self._render_candidate_boards([], self.preview_board)
        self._draw_preview_board()
        self._draw_all()

        max_plies_value = self.vars["max_plies"].get()
        if max_plies_value <= 0:
            max_plies_value = None

        params = {
            "rounds": self.vars["rounds"].get(),
            "games_per_round": self.vars["games"].get(),
            "arena_games": self.vars["arena"].get(),
            "max_plies": max_plies_value,
            "batch_size": self.vars["batch"].get(),
            "epochs_per_round": self.vars["epochs"].get(),
            "lr": self.vars["lr"].get(),
            "epsilon": self.vars["eps"].get(),
            "repetition_draw": self.vars["repeat_draw"].get(),
            "repetition_penalty": self.vars["repeat_penalty"].get(),
            "move_temperature": self.vars["move_temp"].get(),
            "move_noise_std": self.vars["move_noise"].get(),
            "arena_temperature": self.vars["arena_temp"].get(),
            "arena_noise_std": self.vars["arena_noise"].get(),
            "draw_penalty": self.vars["draw_penalty"].get(),
            "stalemate_extra_penalty": self.vars["stalemate_penalty"].get(),
            "material_target_weight": self.vars["material_weight"].get(),
            "search_mode": self.vars["search_mode"].get(),
            "lookahead_depth": self.vars["lookahead_depth"].get(),
            "simulations_per_move": self.vars["sims_per_move"].get(),
            "rollout_temperature": self.vars["rollout_temp"].get(),
            "rollout_noise_std": self.vars["rollout_noise"].get(),
            "value_scale": self.vars["value_scale"].get(),
            "enable_bootstrap": bool(self.vars["bootstrap_on"].get()),
            "bootstrap_rounds": self.vars["bootstrap_rounds"].get(),
            "bootstrap_games_per_round": self.vars["bootstrap_games"].get(),
            "bootstrap_eval_games": self.vars["bootstrap_eval"].get(),
            "bootstrap_target_winrate": self.vars["bootstrap_target"].get(),
            "accept_threshold": self.vars["threshold"].get(),
            "checkpoint_dir": self.vars["ckpt"].get(),
            "device": "cpu",
        }

        self.start_btn.config(state="disabled")
        self.status_var.set("Training...")
        self._log(f"Start: {params}")

        def _callback(event):
            self.msg_queue.put(("event", event))

        def _worker():
            try:
                result = train_with_selection(on_progress=_callback, **params)
                self.msg_queue.put(("done", result))
            except Exception as exc:
                self.msg_queue.put(("error", str(exc)))

        self.training_thread = threading.Thread(target=_worker, daemon=True)
        self.training_thread.start()

    def _drain_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "event":
                    self._handle_event(payload)
                elif kind == "done":
                    self.start_btn.config(state="normal")
                    self.status_var.set("Done")
                    self._log(f"Done. Checkpoint: {payload['checkpoint']}")
                elif kind == "error":
                    self.start_btn.config(state="normal")
                    self.status_var.set("Error")
                    self._log(f"Error: {payload}")
        except queue.Empty:
            pass

        self.root.after(100, self._drain_queue)

    def _handle_event(self, event):
        et = event.get("type")
        if et == "move":
            base_before = copy.deepcopy(self.preview_board)
            candidates = event.get("candidates", []) or []
            actor = str(event.get("actor", "model")).lower()
            actor_tag = "MODEL" if actor == "model" else "BOT"
            # Keep previous candidate boards visible when this move was produced by
            # a non-search actor (e.g. material bot), which may not provide candidates.
            if candidates:
                self._render_candidate_boards(candidates, base_before)
            elif self.candidate_status_var is not None:
                self.candidate_status_var.set(f"{actor_tag} move without candidate list")
            self._apply_preview_move(event)
            self.calc_text.delete("1.0", "end")
            for idx, cand in enumerate(candidates, start=1):
                csrc = self._sq_name(cand.get("from"))
                cdst = self._sq_name(cand.get("to"))
                cs = float(cand.get("score", 0.0))
                self.calc_text.insert("end", f"{idx:02d}. {csrc}->{cdst}  score={cs:+.4f}\n")
            self.calc_text.see("1.0")

            src = self._sq_name(event.get("from"))
            dst = self._sq_name(event.get("to"))
            q = float(event.get("q", 0.0))
            rep = float(event.get("rep", 1.0))
            color = event.get("color", "?")
            mode = event.get("mode")
            if mode == "selection":
                self.moves_text.insert("end", f"{event.get('ply', 0) + 1:03d}. [{actor_tag}] {color[:1].upper()} {src}->{dst}  q={q:+.3f} rep={rep:.0f}\n")
                self.moves_text.see("end")
                self._log(
                    f"R{event.get('round', '?')} G{event.get('game', '?')} P{event.get('ply', 0):03d} [{actor_tag}] {color}: {src}->{dst}  q={q:+.3f} rep={rep:.0f}"
                )
            elif mode == "bootstrap":
                self.moves_text.insert("end", f"{event.get('ply', 0) + 1:03d}. [{actor_tag}] {color[:1].upper()} {src}->{dst}  q={q:+.3f} rep={rep:.0f}\n")
                self.moves_text.see("end")
                self._log(
                    f"B{event.get('round', '?')} G{event.get('game', '?')} P{event.get('ply', 0):03d} [{actor_tag}] {color}: {src}->{dst}  q={q:+.3f} rep={rep:.0f}"
                )
            else:
                self.moves_text.insert("end", f"{event.get('ply', 0) + 1:03d}. [{actor_tag}] {color[:1].upper()} {src}->{dst}  q={q:+.3f} rep={rep:.0f}\n")
                self.moves_text.see("end")
                self._log(
                    f"G{event.get('game', '?')} P{event.get('ply', 0):03d} [{actor_tag}] {color}: {src}->{dst}  q={q:+.3f} rep={rep:.0f}"
                )
        elif et == "bootstrap_game":
            self.loss_points.append(float(event.get("loss", 0.0)))
            self._draw_series(self.loss_canvas, self.loss_points, "Loss per update", "#bf616a")
            self.status_var.set(
                f"Bootstrap {event['round']}/{event['rounds']} game {event['game']}/{event['games_per_round']}"
                f" | stop={event.get('final_state', 'ongoing')}"
            )
        elif et == "bootstrap_round_end":
            wr = float(event["bot_eval"].get("model_winrate", 0.0))
            self.winrate_points.append(wr)
            self.accept_points.append(1.0 if event.get("passed") else 0.0)
            self._draw_series(self.win_canvas, self.winrate_points, "Arena winrate (candidate)", "#a3be8c", y_min=0.0, y_max=1.0)
            self._draw_series(self.accept_canvas, self.accept_points, "Accepted rounds (1=yes, 0=no)", "#88c0d0", y_min=0.0, y_max=1.0)
            self._log(
                f"Bootstrap round {event['round']}: bot_winrate={wr:.3f} | passed={event.get('passed')} | ckpt={event.get('checkpoint')}"
            )
        elif et == "round_game":
            self.loss_points.append(float(event.get("loss", 0.0)))
            self._draw_series(self.loss_canvas, self.loss_points, "Loss per update", "#bf616a")
            self.status_var.set(
                f"Round {event['round']}/{event['rounds']} game {event['game']}/{event['games_per_round']}"
                f" | stop={event.get('final_state', 'ongoing')}"
            )
        elif et == "round_end":
            wr = float(event["arena"]["candidate_winrate"])
            accepted = 1.0 if event.get("accepted") else 0.0
            self.winrate_points.append(wr)
            self.accept_points.append(accepted)

            self._draw_series(self.win_canvas, self.winrate_points, "Arena winrate (candidate)", "#a3be8c", y_min=0.0, y_max=1.0)
            self._draw_series(self.accept_canvas, self.accept_points, "Accepted rounds (1=yes, 0=no)", "#88c0d0", y_min=0.0, y_max=1.0)

            self._log(
                f"Round {event['round']}: winrate={wr:.3f} | accepted={event['accepted']} | ckpt={event['checkpoint']}"
            )

    def _draw_all(self):
        self._draw_series(self.loss_canvas, self.loss_points, "Loss per update", "#bf616a")
        self._draw_series(self.win_canvas, self.winrate_points, "Arena winrate (candidate)", "#a3be8c", y_min=0.0, y_max=1.0)
        self._draw_series(self.accept_canvas, self.accept_points, "Accepted rounds (1=yes, 0=no)", "#88c0d0", y_min=0.0, y_max=1.0)

    def _draw_series(self, canvas, values, title, color, y_min=None, y_max=None):
        canvas.update_idletasks()
        w = max(1, canvas.winfo_width())
        h = max(1, canvas.winfo_height())
        canvas.delete("all")

        canvas.create_text(12, 10, text=title, fill="#d8dee9", anchor="w")

        if not values:
            return

        pad = 24
        plot_w = max(1, w - 2 * pad)
        plot_h = max(1, h - 2 * pad)

        vmin = min(values) if y_min is None else y_min
        vmax = max(values) if y_max is None else y_max
        if vmax - vmin < 1e-9:
            vmax = vmin + 1e-9

        pts = []
        n = len(values)
        for i, v in enumerate(values):
            x = pad + (plot_w * i / max(1, n - 1))
            y = pad + plot_h * (1.0 - (v - vmin) / (vmax - vmin))
            pts.extend([x, y])

        canvas.create_rectangle(pad, pad, pad + plot_w, pad + plot_h, outline="#4c566a")
        if len(pts) >= 4:
            canvas.create_line(*pts, fill=color, width=2)
        else:
            canvas.create_oval(pts[0] - 2, pts[1] - 2, pts[0] + 2, pts[1] + 2, fill=color, outline=color)

        canvas.create_text(w - 10, 10, text=f"n={len(values)}", fill="#d8dee9", anchor="e")


if __name__ == "__main__":
    root = tk.Tk()
    TrainDashboard(root)
    root.mainloop()
