""" tkinter interface is always time consuming, so I ask claude to write me an ui based on my chess engine, and I will modify it to fit my needs. I will also add some features to it, such as a move list, a clock, and a board editor."""


import os
import tkinter as tk
from chessEngine import (
    ChessBoard, ChessPiece, Point2D,
    Queen, Rook, Bishop, Knight, King
)
from chessBrain import ChessBrain, load_checkpoint, play_one_ai_move

# ------------------------------------------------------------------ #
#  Constantes                                                          #
# ------------------------------------------------------------------ #

PIECE_SYMBOLS = {
    ("Pawn",   True):  "♙", ("Pawn",   False): "♟",
    ("Queen",  True):  "♕", ("Queen",  False): "♛",
    ("Rook",   True):  "♖", ("Rook",   False): "♜",
    ("Bishop", True):  "♗", ("Bishop", False): "♝",
    ("Knight", True):  "♘", ("Knight", False): "♞",
    ("King",   True):  "♔", ("King",   False): "♚",
}

COLOR_LIGHT   = "#F0D9B5"
COLOR_DARK    = "#B58863"
COLOR_SELECT  = "#7FC97F"
COLOR_MOVE    = "#7EC8E3"
COLOR_CAPTURE = "#E06C6C"
COLOR_BG      = "#2B2B2B"
COLOR_COORD   = "#CCCCCC"

MATERIAL_VALUES = {
    "Pawn": 1,
    "Knight": 3,
    "Bishop": 3,
    "Rook": 5,
    "Queen": 9,
    "King": 0,
}

CELL_SIZE  = 70
BOARD_SIZE = 8

# Espace reserve aux coordonnees
PAD_LEFT   = 28   # chiffres 1-8 (rangees)  a gauche
PAD_BOTTOM = 24   # lettres  a-h (colonnes) en bas


# ------------------------------------------------------------------ #
#  Interface principale                                                #
# ------------------------------------------------------------------ #

class ChessUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Echecs")
        self.root.resizable(False, False)
        self.root.configure(bg=COLOR_BG)

        self.board         = ChessBoard()
        self.selectedPiece = None
        self.selectedPos   = None
        self.legalMoves    = []
        self.currentTurn   = True   # True = blancs commencent
        self.flipped       = False  # False = blancs en bas
        self.gameOver      = False
        self.aiSelfPlayRunning = False
        self.aiModel = None
        self.aiPly = 0

        self._build_ui()
        self._update_info_bar()
        self._draw_board()

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def _build_ui(self):
        canvasW = PAD_LEFT  + CELL_SIZE * BOARD_SIZE
        canvasH = CELL_SIZE * BOARD_SIZE + PAD_BOTTOM

        self.canvas = tk.Canvas(
            self.root,
            width=canvasW, height=canvasH,
            bg=COLOR_BG, highlightthickness=0
        )
        self.canvas.pack(padx=16, pady=(16, 6))
        self.canvas.bind("<Button-1>", self._on_click)

        # --- Barre info ---
        infoFrame = tk.Frame(self.root, bg=COLOR_BG)
        infoFrame.pack(fill="x", padx=16, pady=(0, 4))

        self.infoVar = tk.StringVar(value="Tour des Blancs")
        tk.Label(
            infoFrame, textvariable=self.infoVar,
            font=("Helvetica", 13, "bold"),
            bg=COLOR_BG, fg="white"
        ).pack(side="left")

        self.materialVar = tk.StringVar(value="Materiel  Blancs: 39  |  Noirs: 39")
        tk.Label(
            infoFrame, textvariable=self.materialVar,
            font=("Helvetica", 11, "bold"),
            bg=COLOR_BG, fg=COLOR_COORD
        ).pack(side="right")

        # --- Boutons ---
        btnFrame = tk.Frame(self.root, bg=COLOR_BG)
        btnFrame.pack(fill="x", padx=16, pady=(0, 14))

        btn_style = dict(
            font=("Helvetica", 11),
            bg="#444444", fg="white",
            activebackground="#666666",
            relief="flat", padx=12, pady=5
        )

        tk.Button(btnFrame, text="⟳  Retourner",
                  command=self._flip_board, **btn_style
                  ).pack(side="left", padx=(0, 8))

        tk.Button(btnFrame, text="Nouvelle partie",
                  command=self._new_game, **btn_style
                  ).pack(side="left")

        self.aiBtn = tk.Button(
            btnFrame,
            text="Demo IA",
            command=self._toggle_ai_self_play,
            **btn_style
        )
        self.aiBtn.pack(side="left", padx=(8, 0))

    # ------------------------------------------------------------------ #
    #  Conversion logique <-> pixel                                        #
    #                                                                      #
    #  Systeme logique du moteur :                                         #
    #    x = colonne 0..7  (a=0 .. h=7)                                   #
    #    y = rangee  0..7  (1=0 .. 8=7)                                   #
    #    blancs : y=0 (1ere rangee), noirs : y=7 (8e rangee)              #
    #                                                                      #
    #  Affichage canvas (origine haut-gauche) :                            #
    #    PAD_LEFT px a gauche = chiffres                                   #
    #    PAD_BOTTOM px en bas = lettres                                    #
    # ------------------------------------------------------------------ #

    def _to_pixel(self, pos: Point2D):
        """Coin superieur-gauche de la case logique pos."""
        if not self.flipped:
            # blancs en bas : colonne a=0 a gauche, rangee 1 en bas
            col = pos.x
            row = BOARD_SIZE - 1 - pos.y   # y=0 -> row=7 (bas), y=7 -> row=0 (haut)
        else:
            # noirs en bas : colonne h=0 a gauche, rangee 8 en bas
            col = BOARD_SIZE - 1 - pos.x
            row = pos.y                    # y=7 -> row=7 (bas), y=0 -> row=0 (haut)
        px = PAD_LEFT + col * CELL_SIZE
        py = row * CELL_SIZE
        return px, py

    def _to_board(self, px, py):
        """Pixel canvas -> Point2D logique (None si hors plateau)."""
        col = (px - PAD_LEFT) // CELL_SIZE
        row = py // CELL_SIZE
        if not (0 <= col < BOARD_SIZE and 0 <= row < BOARD_SIZE):
            return None
        if not self.flipped:
            x = col
            y = BOARD_SIZE - 1 - row
        else:
            x = BOARD_SIZE - 1 - col
            y = row
        return Point2D(x, y)

    # ------------------------------------------------------------------ #
    #  Dessin                                                              #
    # ------------------------------------------------------------------ #

    def _draw_board(self):
        self.canvas.delete("all")
        for x in range(BOARD_SIZE):
            for y in range(BOARD_SIZE):
                self._draw_cell(Point2D(x, y))
        self._draw_coordinates()

    def _draw_coordinates(self):
        font = ("Helvetica", 10, "bold")

        for i in range(BOARD_SIZE):
            # -- Chiffres a gauche (rangees = axe y du moteur) --
            # La rangee visuelle i correspond a :
            #   flipped=False -> y = BOARD_SIZE-1-i  (row 0 en haut = y=7 = rangee 8)
            #   flipped=True  -> y = i               (row 0 en haut = y=0 = rangee 1)
            if not self.flipped:
                number = str(BOARD_SIZE - i)   # row 0 -> "8", row 7 -> "1"
            else:
                number = str(i + 1)            # row 0 -> "1", row 7 -> "8"

            cy = i * CELL_SIZE + CELL_SIZE // 2
            self.canvas.create_text(
                PAD_LEFT // 2, cy,
                text=number, font=font, fill=COLOR_COORD, anchor="center"
            )

            # -- Lettres en bas (colonnes = axe x du moteur) --
            if not self.flipped:
                letter = chr(ord("a") + i)          # col 0 -> "a"
            else:
                letter = chr(ord("a") + BOARD_SIZE - 1 - i)  # col 0 -> "h"

            cx = PAD_LEFT + i * CELL_SIZE + CELL_SIZE // 2
            cy2 = BOARD_SIZE * CELL_SIZE + PAD_BOTTOM // 2
            self.canvas.create_text(
                cx, cy2,
                text=letter, font=font, fill=COLOR_COORD, anchor="center"
            )

    def _draw_cell(self, pos: Point2D):
        px, py = self._to_pixel(pos)
        x2, y2 = px + CELL_SIZE, py + CELL_SIZE

        # Couleur de fond
        isLight   = (pos.x + pos.y) % 2 == 0
        baseColor = COLOR_LIGHT if isLight else COLOR_DARK

        if self.selectedPos is not None and pos == self.selectedPos:
            color = COLOR_SELECT
        elif pos in [p for p, _ in self.legalMoves]:
            willTake = any(p == pos and wt for p, wt in self.legalMoves)
            color = COLOR_CAPTURE if willTake else COLOR_MOVE
        else:
            color = baseColor

        self.canvas.create_rectangle(px, py, x2, y2, fill=color, outline="")

        # Piece
        piece = self.board[pos]()
        if piece is not None:
            symbol    = PIECE_SYMBOLS.get((piece.name, piece.color), "?")
            # Rendu explicite: pieces blanches visuellement claires, noires visuellement sombres.
            textColor = "#F5F5F5" if piece.color else "#1A1A1A"
            outlineColor = "#1A1A1A" if piece.color else "#F5F5F5"
            cx = px + CELL_SIZE // 2
            cy = py + CELL_SIZE // 2

            # Petit contour pour garantir le contraste sur cases claires et foncees.
            for ox, oy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                self.canvas.create_text(
                    cx + ox, cy + oy,
                    text=symbol,
                    font=("Helvetica", int(CELL_SIZE * 0.60)),
                    fill=outlineColor
                )
            self.canvas.create_text(
                cx, cy,
                text=symbol,
                font=("Helvetica", int(CELL_SIZE * 0.60)),
                fill=textColor
            )

        # Point indicateur coup legal (case vide)
        if pos in [p for p, _ in self.legalMoves] and self.board[pos].is_empty():
            r  = CELL_SIZE // 7
            cx = px + CELL_SIZE // 2
            cy = py + CELL_SIZE // 2
            self.canvas.create_oval(
                cx - r, cy - r, cx + r, cy + r,
                # Tkinter n'accepte pas les couleurs RGBA hex (ex: #RRGGBBAA)
                fill="#4A4A4A", outline=""
            )

    # ------------------------------------------------------------------ #
    #  Interaction                                                         #
    # ------------------------------------------------------------------ #

    def _on_click(self, event):
        if self.aiSelfPlayRunning:
            return
        if self.gameOver:
            return

        pos = self._to_board(event.x, event.y)
        if pos is None:
            return

        clickedPiece = self.board[pos]()

        if self.selectedPiece is None:
            # Selectionner une piece du joueur courant
            if clickedPiece is not None and clickedPiece.color == self.currentTurn:
                self.selectedPiece = clickedPiece
                self.selectedPos   = pos
                self.legalMoves    = self._get_legal_moves(clickedPiece)
                self._draw_board()
        else:
            move = next(((p, wt) for p, wt in self.legalMoves if p == pos), None)
            if move is not None:
                self._apply_move(self.selectedPiece, pos)
            elif clickedPiece is not None and clickedPiece.color == self.currentTurn:
                # Reselection d'une autre piece alliee
                self.selectedPiece = clickedPiece
                self.selectedPos   = pos
                self.legalMoves    = self._get_legal_moves(clickedPiece)
                self._draw_board()
            else:
                self._deselect()

    def _deselect(self):
        self.selectedPiece = None
        self.selectedPos   = None
        self.legalMoves    = []
        self._draw_board()

    # ------------------------------------------------------------------ #
    #  Logique                                                             #
    # ------------------------------------------------------------------ #

    def _get_legal_moves(self, piece):
        moves = []
        for x in range(BOARD_SIZE):
            for y in range(BOARD_SIZE):
                pos = Point2D(x, y)
                if pos == piece.position:
                    continue
                willTake = not self.board[pos].is_empty()
                # En passant = prise
                if (self.board.enPassantTarget is not None
                        and pos == self.board.enPassantTarget
                        and type(piece) is ChessPiece):
                    willTake = True
                if self.board.is_legal_move(piece, pos):
                    moves.append((pos, willTake))
        return moves

    def _material_count(self):
        white, black = 0, 0
        for x in range(BOARD_SIZE):
            for y in range(BOARD_SIZE):
                piece = self.board[Point2D(x, y)]()
                if piece is None:
                    continue
                value = MATERIAL_VALUES.get(piece.name, 0)
                if piece.color:
                    white += value
                else:
                    black += value
        return white, black

    def _update_info_bar(self):
        white, black = self._material_count()
        self.materialVar.set(f"Materiel  Blancs: {white}  |  Noirs: {black}")

        state = self.board.get_game_state(self.currentTurn)
        turnStr = "Blancs" if self.currentTurn else "Noirs"

        if state == "checkmate":
            winner = "Noirs" if self.currentTurn else "Blancs"
            self.infoVar.set(f"Echec et mat - {winner} gagnent")
            self.gameOver = True
        elif state == "stalemate":
            self.infoVar.set("Pat - Partie nulle")
            self.gameOver = True
        elif state == "check":
            self.infoVar.set(f"Tour des {turnStr} (Echec)")
            self.gameOver = False
        else:
            self.infoVar.set(f"Tour des {turnStr}")
            self.gameOver = False

    def _apply_move(self, piece, position):
        pieceBefore = type(piece)
        if not self.board.move_piece(piece, position):
            self._deselect()
            return

        # Si le moteur a deja promu automatiquement, on laisse le joueur choisir
        newPiece = self.board[position]()
        if newPiece is not None and not isinstance(newPiece, pieceBefore):
            self._ask_promotion(position)

        self.currentTurn = not self.currentTurn
        self._update_info_bar()
        self._deselect()

    def _ask_promotion(self, position):
        win = tk.Toplevel(self.root)
        win.title("Promotion")
        win.resizable(False, False)
        win.grab_set()
        win.configure(bg=COLOR_BG)

        color = self.board[position]().color
        tk.Label(
            win, text="Choisissez la pièce :",
            font=("Helvetica", 12), bg=COLOR_BG, fg="white"
        ).pack(pady=10)

        frame = tk.Frame(win, bg=COLOR_BG)
        frame.pack(padx=16, pady=(0, 14))

        def choose(Piece):
            promoted = Piece(color, position)
            self.board[position].set_piece(promoted)
            win.destroy()
            self._update_info_bar()
            self._draw_board()

        for Piece in [Queen, Rook, Bishop, Knight]:
            sym = PIECE_SYMBOLS.get((Piece.name, color), "?")
            tk.Button(
                frame, text=sym,
                font=("Helvetica", 32), width=2,
                relief="flat", bg="#444444", fg="white",
                activebackground="#666666",
                command=lambda P=Piece: choose(P)
            ).pack(side="left", padx=6)

    # ------------------------------------------------------------------ #
    #  Actions globales                                                    #
    # ------------------------------------------------------------------ #

    def _flip_board(self):
        self.flipped = not self.flipped
        self._deselect()

    def _new_game(self):
        self.aiSelfPlayRunning = False
        self.aiPly = 0
        self.aiBtn.config(text="Demo IA")
        self.board         = ChessBoard()
        self.selectedPiece = None
        self.selectedPos   = None
        self.legalMoves    = []
        self.currentTurn   = True
        self.flipped       = False
        self.gameOver      = False
        self._update_info_bar()
        self._draw_board()

    def _toggle_ai_self_play(self):
        if self.aiSelfPlayRunning:
            self.aiSelfPlayRunning = False
            self.aiBtn.config(text="Demo IA")
            return

        if self.aiModel is None:
            ckpt = os.path.join("checkpoints", "active", "champion_latest.pt")
            if os.path.exists(ckpt):
                loaded = load_checkpoint(ckpt)
                self.aiModel = loaded["model"]
            else:
                self.aiModel = ChessBrain()

        self.aiSelfPlayRunning = True
        self.aiBtn.config(text="Stop Demo IA")
        self._step_ai_self_play()

    def _step_ai_self_play(self):
        if not self.aiSelfPlayRunning:
            return

        if self.gameOver:
            self.aiSelfPlayRunning = False
            self.aiBtn.config(text="Demo IA")
            return

        moved, next_turn, _ = play_one_ai_move(
            model=self.aiModel,
            board=self.board,
            color_to_move=self.currentTurn,
            ply=self.aiPly,
            max_plies=220,
            epsilon=0.08,
            device="cpu",
        )

        if not moved:
            self._update_info_bar()
            self.aiSelfPlayRunning = False
            self.aiBtn.config(text="Demo IA")
            return

        self.currentTurn = next_turn
        self.aiPly += 1
        self._update_info_bar()
        self._deselect()

        if self.gameOver:
            self.aiSelfPlayRunning = False
            self.aiBtn.config(text="Demo IA")
            return

        self.root.after(180, self._step_ai_self_play)


# ------------------------------------------------------------------ #
#  Point d'entree                                                      #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    root = tk.Tk("Echecs")
    ChessUI(root)
    
    root.mainloop()
