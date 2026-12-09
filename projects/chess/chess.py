import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import Cerebrum_v1
from Cerebrum_v1 import AI
import copy

board = [
    [-0.64, -0.32, -0.48, -0.8, -1.0, -0.48, -0.32, -0.64],
    [-0.16, -0.16, -0.16, -0.16, -0.16, -0.16, -0.16, -0.16],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0.16, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16],
    [0.64, 0.32, 0.48, 1.0, 0.8, 0.48, 0.32, 0.64]
]

def side(x):
    return (x > 0) - (x < 0)



def move(b, x, y, x1, y1):
    p = b[y][x]
    b[y][x] = 0
    b[y1][x1] = p
def simulate(board, com):
    brd = copy.deepcopy(board)

    if brd[com[2]][com[1]] != com[0]:
        print("wrong")
        return None

    piece = com[0]
    x, y = com[1], com[2]
    x1, y1 = com[3], com[4]

    if abs(piece) == 1.0:
        moving = x - x1

        if moving == -2:  # short
            move(brd, x + 3 * (1 if piece > 0 else -1), y, x1 - 1, y1)

        elif moving == 2:  # long
            move(brd, x - 4 * (1 if piece > 0 else -1), y, x1 + 1, y1)

    move(brd, x, y, x1, y1)

    return brd   
        
















def on_board(x, y):
    return 0 <= x < 8 and 0 <= y < 8


index_to_piece = {0.16:"pawn",
                  0.32:"knight",
                  0.48:"bishop",
                  0.64:"rook",
                  0.8:"queen",
                  1.0:"king",}




class ChessPiece:
    def __init__(self, pos, type, team):
        self.team = team
        
        
        self.x = pos[0]
        self.y = pos[1]
        self.possible_moves = []
        self.type = type
        self.side = None
        if self.type < 0:
            self.side = -1
        else:
            self.side = 1
        self.moved = False

    def add(self, x, y, type=None):
        if type is None:
            type = self.type
        
        self.possible_moves.append((type, self.x, self.y, x, y))
    
    def find_piece(self, x, y):
        for piece in self.team.pieces:
            if piece.x == x and piece.y == y:
                return piece
        return None    

    def can_move_to(self, board, x, y):
        if not on_board(x, y):
            return False

        target = board[y][x]
        return target == 0 or target * self.type < 0

    def sliding_moves(self, board, directions):
        for dx, dy in directions:
            x = self.x
            y = self.y

            while True:
                x += dx
                y += dy

                if not on_board(x, y):
                    break

                target = board[y][x]

                if target == 0:
                    self.add(x, y)
                else:
                    if target * self.type < 0:
                        self.add(x, y)
                    break

    def check_moves(self, board):
        self.possible_moves = []
        direction = 1 if self.type > 0 else -1

        #===============================================================================
        # Pawn
        #===============================================================================
        if abs(self.type) == 0.16:
            forward = self.y + direction
            forward2 = self.y + direction * 2

            if on_board(self.x, forward) and board[forward][self.x] == 0:
                self.add_pawn_move(self.x, forward)

                if self.y == (1 if self.type > 0 else 6):
                    if board[forward2][self.x] == 0:
                        self.add_pawn_move(self.x, forward2)

            for dx in [-1, 1]:
                x = self.x + dx

                if on_board(x, forward):
                    target = board[forward][x]

                    if target != 0 and target * self.type < 0:
                        self.add_pawn_move(x, forward)

        #===============================================================================
        # Knight
        #===============================================================================
        elif abs(self.type) == 0.32:
            offsets = [
                (-2, 1), (-2, -1),
                (2, 1), (2, -1),
                (-1, 2), (1, 2),
                (-1, -2), (1, -2)
            ]

            for dx, dy in offsets:
                x = self.x + dx
                y = self.y + dy

                if self.can_move_to(board, x, y):
                    self.add(x, y)

        #===============================================================================
        # Bishop
        #===============================================================================
        elif abs(self.type) == 0.48:
            directions = [
                (1, 1), (1, -1),
                (-1, 1), (-1, -1)
            ]
            self.sliding_moves(board, directions)

        #===============================================================================
        # Rook
        #===============================================================================
        elif abs(self.type) == 0.64:
            directions = [
                (0, 1), (0, -1),
                (1, 0), (-1, 0)
            ]
            self.sliding_moves(board, directions)

        #===============================================================================
        # Queen
        #===============================================================================
        elif abs(self.type) == 0.8:
            directions = [
                (0, 1), (0, -1),
                (1, 0), (-1, 0),
                (1, 1), (1, -1),
                (-1, 1), (-1, -1)
            ]
            self.sliding_moves(board, directions)

        #===============================================================================
        # King
        #===============================================================================
        elif abs(self.type) == 1.0:
            for y in [1, 0, -1]:
                for x in [1, 0, -1]:
                    if y == 0 and x == 0:
                        continue

                    coord = [self.x + x, self.y + y]

                    if self.can_move_to(board, *coord):
                        self.add(*coord)
            if not self.moved:

                # short
                rook = self.find_piece(self.x + 3 * self.side, self.y)

                if rook is not None:
                    if not rook.moved and rook.type == 0.64 * self.side:                       # doblecheck   team has only pieces of its color
                        if board[self.y][self.x + 1] == 0 and board[self.y][self.x + 2] == 0:
                            self.add(self.x + 2, self.y)

                # long
                rook = self.find_piece(self.x - 4 * self.side, self.y)

                if rook is not None:
                    if not rook.moved and rook.type == 0.64 * self.side:                       # doblecheck   team has only pieces of its color
                        if (board[self.y][self.x - 1] == 0 and
                            board[self.y][self.x - 2] == 0 and
                            board[self.y][self.x - 3] == 0):
                            self.add(self.x - 2, self.y)
        
                
            
            
            
            
            
            
        return self.possible_moves

    def add_pawn_move(self, x, y):
        if y == (7 if self.type > 0 else 0):
            sign = 1 if self.type > 0 else -1

            for piece_type in [0.32, 0.48, 0.64, 0.8]:
                self.add(x, y, piece_type * sign)
        else:
            self.add(x, y)


class Team:
    def __init__(self, color, AI):
        self.pieces = []
        self.possiblemoves = []
        self.ai = AI
        self.color = color
        self.sign = 1 if color == "white" else -1
        
        
        x, y = 0, 0
        for row in board:
            x = 0
            for piece in row:
                if side(piece) == self.sign:
                    self.add_piece((x, y), piece)
                x += 1
            y += 1        
        

    def add_piece(self, pos, type):
        piece = ChessPiece(pos, abs(type) * self.sign, self)
        self.pieces.append(piece)

    def check_moves(self, board):
        self.possiblemoves = []

        for piece in self.pieces:
            self.possiblemoves.extend(piece.check_moves(board))

        return self.possiblemoves

    
    
    def turn(self):
        global board
        
        self.check_moves(board)
        rating = {}
        
        for move in self.possiblemoves:
            simboard = simulate(board, move)

            inputs = np.concatenate((
                np.array(board).flatten(),
                np.array(simboard).flatten(),
                np.array(move)
            ))

            result = self.ai.calculate(inputs)
            result = float(result[0])
            rating[result] = move
            
        index = max(rating.keys())
        best_move = rating[index]
                
                
                
        board = simulate(board, best_move)
        
        
        
        