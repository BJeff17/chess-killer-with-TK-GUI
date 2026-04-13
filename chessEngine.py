import copy


class Point2D:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __getitem__(self, key):
        if key == "x":
            return self.x
        if key == "y":
            return self.y
        
    def __add__(self, other):
        return Point2D(self.x+other.x, self.y+other.y)
    def __neg__(self):
        return Point2D(-self.x, -self.y)
    def __sub__(self, other):
        return Point2D(self.x - other.x, self.y - other.y)
    def __mul__(self, other):
        return Point2D(self.x*other, self.y*other)
    def __rmul__(self, other):
        return Point2D(self.x*other, self.y*other)
    def __floordiv__(self, other):
        return Point2D(self.x//other, self.y//other)
    def __eq__(self, value):
        if not isinstance(value, Point2D):
            return False
        return self.x == value.x and self.y == value.y
    def __repr__(self):
        return f"Point2D({self.x}, {self.y})"


class ChessCase:
    def __init__(self, color: bool, position):
        self.color = color
        self.content = None
        self.position = position
    
    def set_piece(self, content):
        self.content = content

    def is_empty(self):
        return self.content is None

    def is_capturable_by(self, piece):
        if self.content is None:
            return False
        return self.content.color != piece.color
                
    def __call__(self):
        return self.content


class ChessPiece:
    """
    The default piece is a Pawn
    """
    name = "Pawn"
    moveMatrix = [Point2D(0,1), Point2D(0,2)]
    takingMoves = [Point2D(1,1), Point2D(-1,1)]
    contactPiece = True

    def __init__(self, color: bool, position: Point2D):
        self.color = color
        self.isFirstMove = True
        self.canPromote = True 
        self.position = position
        
    def onBoardVerification(self, board, position, willTake=False):
        if willTake:
            return board[position].is_capturable_by(self)
        return board[position].is_empty()

    def _forward_direction(self):
        # Blancs (True) avancent vers y+, noirs (False) vers y-
        return 1 if self.color else -1

    def canMoveTo(self, board, position, willTake=False):
        direction = self._forward_direction()
        if willTake:
            if (position - self.position) * direction in self.takingMoves:
                if self.onBoardVerification(board, position, willTake=True):
                    return True
            # En passant
            enPassantTarget = board.enPassantTarget
            if enPassantTarget is not None and position == enPassantTarget:
                if (position - self.position) * direction in self.takingMoves:
                    return True
        else:
            d = (position - self.position) * direction
            if d in self.moveMatrix:
                if d == Point2D(0,2):
                    if self.isFirstMove and self.onBoardVerification(board, position):
                        # verifie la case intermediaire
                        middlePos = self.position + Point2D(0, direction)
                        if board[middlePos].is_empty():
                            return True
                    return False
                if self.onBoardVerification(board, position):
                    return True
        return False

    def move(self, board, position):
        # En passant : si le pion avance de 2, on enregistre la cible
        direction = self._forward_direction()
        d = (position - self.position) * direction
        if d == Point2D(0, 2):
            board.enPassantTarget = self.position + Point2D(0, direction)
            board.enPassantPawn = self
        else:
            # Capture en passant effective
            if board.enPassantTarget is not None and position == board.enPassantTarget:
                board[board.enPassantPawn.position].set_piece(None)
            board.enPassantTarget = None
            board.enPassantPawn = None
        self.isFirstMove = False
        self.position = position

    def promote(self, Piece=None):
        if Piece is None:
            Piece = Queen
        return Piece(self.color, self.position)


class Queen(ChessPiece):
    name = "Queen"
    moveMatrix = [Point2D(1,0), Point2D(-1,0), Point2D(0,1), Point2D(0,-1), Point2D(1,1), Point2D(-1,1), Point2D(-1,-1), Point2D(1,-1)]
    contactPiece = False

    def __init__(self, color, position):
        super().__init__(color, position)
        self.canPromote = False

    def _get_line_move(self, position):
        delta = position - self.position
        dx, dy = delta.x, delta.y

        if dx == 0 and dy == 0:
            return None, 0

        # Mouvement en ligne: horizontal, vertical ou diagonal parfaite.
        if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            return None, 0

        step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
        step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
        direction = Point2D(step_x, step_y)

        if direction not in self.moveMatrix:
            return None, 0

        distance = max(abs(dx), abs(dy))
        return direction, distance

    def onBoardVerification(self, board, position, willTake=False):
        direction, distance = self._get_line_move(position)
        if direction is None:
            return False

        # Verifie les cases intermediaires
        for step in range(1, distance):
            if not board[self.position + direction * step].is_empty():
                return False

        # Verifie la case d'arrivee
        return board[position].is_empty() or board[position].is_capturable_by(self)

    def canMoveTo(self, board, position, willTake=False):
        direction, _ = self._get_line_move(position)
        if direction is None:
            return False
        return self.onBoardVerification(board, position)

    def move(self, board, position):
        board.enPassantTarget = None
        board.enPassantPawn = None
        self.isFirstMove = False
        self.position = position


class Rook(Queen):
    name = "Rook"
    moveMatrix = [Point2D(1,0), Point2D(-1,0), Point2D(0,1), Point2D(0,-1)]
    contactPiece = False

    def move(self, board, position):
        # Si la tour bouge, le roque de ce cote n'est plus possible
        if self.color:
            if self.position == Point2D(0,0):
                board.castlingRights[True][0] = False
            elif self.position == Point2D(7,0):
                board.castlingRights[True][1] = False
        else:
            if self.position == Point2D(0,7):
                board.castlingRights[False][0] = False
            elif self.position == Point2D(7,7):
                board.castlingRights[False][1] = False
        super().move(board, position)


class Bishop(Queen):
    name = "Bishop"
    moveMatrix = [Point2D(1,1), Point2D(-1,1), Point2D(-1,-1), Point2D(1,-1)]
    contactPiece = False


class Knight(ChessPiece):
    name = "Knight"
    moveMatrix = [Point2D(1,2), Point2D(1,-2), Point2D(-1,2), Point2D(-1,-2), Point2D(2,1), Point2D(2,-1), Point2D(-2,1), Point2D(-2,-1)]
    contactPiece = True

    def onBoardVerification(self, board, position, willTake=False):
        return board[position].is_empty() or board[position].is_capturable_by(self)

    def canMoveTo(self, board, position, willTake=False):
        if (position - self.position) in self.moveMatrix:
            return self.onBoardVerification(board, position)
        return False

    def move(self, board, position):
        board.enPassantTarget = None
        board.enPassantPawn = None
        self.isFirstMove = False
        self.position = position


class King(ChessPiece):
    name = "King"
    moveMatrix = [Point2D(1,0), Point2D(-1,0), Point2D(0,1), Point2D(0,-1), Point2D(1,1), Point2D(-1,1), Point2D(-1,-1), Point2D(1,-1)]
    contactPiece = True

    def onBoardVerification(self, board, position, willTake=False):
        return board[position].is_empty() or board[position].is_capturable_by(self)

    def canMoveTo(self, board, position, willTake=False):
        delta = position - self.position

        # Roque
        if delta == Point2D(2, 0) or delta == Point2D(-2, 0):
            return self._canCastle(board, position)

        if delta in self.moveMatrix:
            return self.onBoardVerification(board, position)
        return False

    def _canCastle(self, board, position):
        if not self.isFirstMove:
            return False
        delta = position - self.position
        # Cote grand roque (dame) : delta.x == -2, petit roque : delta.x == 2
        kingsideRook = delta.x == 2
        rights = board.castlingRights[self.color]
        if kingsideRook and not rights[1]:
            return False
        if not kingsideRook and not rights[0]:
            return False

        # Verifie que les cases entre le roi et la tour sont vides
        step = Point2D(1, 0) if kingsideRook else Point2D(-1, 0)
        rookX = 7 if kingsideRook else 0
        rookPos = Point2D(rookX, self.position.y)
        current = self.position + step
        while current.x != rookX:
            if not board[current].is_empty():
                return False
            current = current + step
        # Verifie que la tour est bien presente et n'a pas bougé
        rook = board[rookPos]()
        if rook is None or not isinstance(rook, Rook):
            return False
        if rook.color != self.color or not rook.isFirstMove:
            return False

        # Le roi ne peut pas roquer depuis/e travers une case attaquee.
        if board.is_in_check(self.color):
            return False
        for offset in (1, 2):
            square = self.position + step * offset
            if board.is_square_attacked(square, not self.color):
                return False

        if board.is_square_attacked(position, not self.color):
            return False
        return True

    def move(self, board, position):
        delta = position - self.position
        # Roque : deplace aussi la tour
        if delta == Point2D(2, 0) or delta == Point2D(-2, 0):
            kingsideRook = delta.x == 2
            rookX = 7 if kingsideRook else 0
            newRookX = 5 if kingsideRook else 3
            rookPos = Point2D(rookX, self.position.y)
            newRookPos = Point2D(newRookX, self.position.y)
            rook = board[rookPos]()
            board[rookPos].set_piece(None)
            rook.position = newRookPos
            board[newRookPos].set_piece(rook)

        board.castlingRights[self.color][0] = False
        board.castlingRights[self.color][1] = False
        board.enPassantTarget = None
        board.enPassantPawn = None
        self.isFirstMove = False
        self.position = position


# Alias pour compatibilite


class ChessBoard:
    def __init__(self, size: tuple = (8,8)):
        self.size = size
        self.board = [[ChessCase((i+j)%2, Point2D(i,j)) for j in range(size[1])] for i in range(size[0])]
        # En passant : position cible et pion ayant avancé de 2
        self.enPassantTarget = None
        self.enPassantPawn = None
        # Droits de roque : {color: [queenside, kingside]}
        self.castlingRights = {True: [True, True], False: [True, True]}
        self._initialize_board()

    def __getitem__(self, position):
        return self.board[position.x][position.y]

    def _is_pawn(self, piece):
        # Dans ce projet, le pion est la classe de base ChessPiece.
        return type(piece) is ChessPiece

    def _compute_will_take(self, piece, position):
        willTake = not self[position].is_empty()
        if (not willTake and self.enPassantTarget is not None
                and position == self.enPassantTarget and self._is_pawn(piece)):
            return True
        return willTake

    def find_king(self, color):
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                piece = self.board[x][y]()
                if isinstance(piece, King) and piece.color == color:
                    return Point2D(x, y)
        return None

    def is_square_attacked(self, position, by_color):
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                attacker = self.board[x][y]()
                if attacker is None or attacker.color != by_color:
                    continue

                delta = position - attacker.position

                if self._is_pawn(attacker):
                    direction = 1 if attacker.color else -1
                    if delta * direction in attacker.takingMoves:
                        return True
                    continue

                if isinstance(attacker, King):
                    if delta in attacker.moveMatrix:
                        return True
                    continue

                willTake = not self[position].is_empty()
                if attacker.canMoveTo(self, position, willTake=willTake):
                    return True
        return False

    def is_in_check(self, color):
        kingPos = self.find_king(color)
        if kingPos is None:
            return False
        return self.is_square_attacked(kingPos, not color)

    def _move_leaves_king_in_check(self, piece, position):
        simBoard = copy.deepcopy(self)
        fromPos = Point2D(piece.position.x, piece.position.y)
        toPos = Point2D(position.x, position.y)

        simPiece = simBoard[fromPos]()
        if simPiece is None:
            return True

        if not simBoard.move_piece(simPiece, toPos, validate_check=False):
            return True

        return simBoard.is_in_check(piece.color)

    def is_legal_move(self, piece, position):
        if piece is None:
            return False

        willTake = self._compute_will_take(piece, position)
        if not piece.canMoveTo(self, position, willTake=willTake):
            return False

        if self._move_leaves_king_in_check(piece, position):
            return False

        return True

    def get_legal_moves_for_piece(self, piece):
        if piece is None:
            return []

        moves = []
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                pos = Point2D(x, y)
                if pos == piece.position:
                    continue
                if self.is_legal_move(piece, pos):
                    moves.append(pos)
        return moves

    def get_all_legal_moves(self, color):
        allMoves = []
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                piece = self.board[x][y]()
                if piece is None or piece.color != color:
                    continue
                for pos in self.get_legal_moves_for_piece(piece):
                    allMoves.append((piece, pos))
        return allMoves

    def has_any_legal_move(self, color):
        for x in range(self.size[0]):
            for y in range(self.size[1]):
                piece = self.board[x][y]()
                if piece is None or piece.color != color:
                    continue
                for tx in range(self.size[0]):
                    for ty in range(self.size[1]):
                        pos = Point2D(tx, ty)
                        if pos == piece.position:
                            continue
                        if self.is_legal_move(piece, pos):
                            return True
        return False

    def get_game_state(self, color_to_move):
        inCheck = self.is_in_check(color_to_move)
        hasMove = self.has_any_legal_move(color_to_move)

        if not hasMove:
            if inCheck:
                return "checkmate"
            return "stalemate"

        if inCheck:
            return "check"

        return "ongoing"
    
    def _initialize_board(self):
        if self.size == (8,8):
            for i in range(self.size[0]):
                self.board[i][1].set_piece(ChessPiece(True, Point2D(i,1)))
                self.board[i][6].set_piece(ChessPiece(False, Point2D(i,6)))
            self.board[0][0].set_piece(Rook(True, Point2D(0,0)))
            self.board[7][0].set_piece(Rook(True, Point2D(7,0)))
            self.board[0][7].set_piece(Rook(False, Point2D(0,7)))
            self.board[7][7].set_piece(Rook(False, Point2D(7,7)))

            self.board[1][0].set_piece(Knight(True, Point2D(1,0)))
            self.board[6][0].set_piece(Knight(True, Point2D(6,0)))
            self.board[1][7].set_piece(Knight(False, Point2D(1,7)))
            self.board[6][7].set_piece(Knight(False, Point2D(6,7)))

            self.board[2][0].set_piece(Bishop(True, Point2D(2,0)))
            self.board[5][0].set_piece(Bishop(True, Point2D(5,0)))
            self.board[2][7].set_piece(Bishop(False, Point2D(2,7)))
            self.board[5][7].set_piece(Bishop(False, Point2D(5,7)))

            self.board[3][0].set_piece(Queen(True, Point2D(3,0)))
            self.board[3][7].set_piece(Queen(False, Point2D(3,7)))

            self.board[4][0].set_piece(King(True, Point2D(4,0)))
            self.board[4][7].set_piece(King(False, Point2D(4,7)))
    
    def move_piece(self, piece: ChessPiece, position: Point2D, validate_check=True):
        willTake = self._compute_will_take(piece, position)
        if not piece.canMoveTo(self, position, willTake=willTake):
            return False

        if validate_check and self._move_leaves_king_in_check(piece, position):
            return False

        self[piece.position].set_piece(None)
        piece.move(self, position)
        self[position].set_piece(piece)

        # Promotion automatique du pion
        if self._is_pawn(piece):
            promotionRow = 7 if piece.color else 0
            if position.y == promotionRow:
                promoted = piece.promote()
                self[position].set_piece(promoted)

        return True