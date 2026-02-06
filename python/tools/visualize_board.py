"""Board visualization utilities."""

from typing import List, Optional


PIECE_CHARS = {
    0: 'I',
    1: 'O',
    2: 'T',
    3: 'S',
    4: 'Z',
    5: 'J',
    6: 'L',
}


def print_board(board: List[List[int]], height: int = 20):
    """Print a text representation of the board."""
    print("+" + "-" * 10 + "+")
    for y in range(height - 1, -1, -1):
        row = board[y] if y < len(board) else [0] * 10
        line = "|"
        for cell in row:
            line += "#" if cell else " "
        line += "|"
        print(line)
    print("+" + "-" * 10 + "+")


def board_to_string(board: List[List[int]], height: int = 20) -> str:
    """Convert board to string representation."""
    lines = ["+" + "-" * 10 + "+"]
    for y in range(height - 1, -1, -1):
        row = board[y] if y < len(board) else [0] * 10
        line = "|" + "".join("#" if cell else " " for cell in row) + "|"
        lines.append(line)
    lines.append("+" + "-" * 10 + "+")
    return "\n".join(lines)


def print_side_by_side(board1: List[List[int]], board2: List[List[int]],
                        label1: str = "P0", label2: str = "P1", height: int = 20):
    """Print two boards side by side."""
    width = 12  # 10 + 2 borders
    gap = "   "

    # Headers
    print(f"{label1:^{width}}{gap}{label2:^{width}}")

    # Top border
    print("+" + "-" * 10 + "+" + gap + "+" + "-" * 10 + "+")

    for y in range(height - 1, -1, -1):
        row1 = board1[y] if y < len(board1) else [0] * 10
        row2 = board2[y] if y < len(board2) else [0] * 10

        line1 = "|" + "".join("#" if cell else " " for cell in row1) + "|"
        line2 = "|" + "".join("#" if cell else " " for cell in row2) + "|"

        print(line1 + gap + line2)

    # Bottom border
    print("+" + "-" * 10 + "+" + gap + "+" + "-" * 10 + "+")


def print_queue(queue: List[int], hold: Optional[int] = None):
    """Print the piece queue and hold."""
    queue_str = " ".join(PIECE_CHARS.get(p, "?") for p in queue[:5])
    hold_str = PIECE_CHARS.get(hold, "-") if hold is not None else "-"
    print(f"Hold: [{hold_str}]  Queue: {queue_str}")


def print_stats(stats: dict):
    """Print game statistics."""
    print(f"Pieces: {stats.get('pieces', 0):4d} | "
          f"Lines: {stats.get('lines', 0):3d} | "
          f"Attack: {stats.get('attack', 0):3d} | "
          f"B2B: {'Yes' if stats.get('b2b', False) else 'No'} | "
          f"Combo: {stats.get('combo', 0)}")


if __name__ == "__main__":
    # Demo
    board = [[0] * 10 for _ in range(20)]

    # Add some blocks
    for x in range(10):
        board[0][x] = 1
    for x in range(6):
        board[1][x] = 1
    board[1][8] = 1
    board[1][9] = 1

    print("Single board:")
    print_board(board)

    print("\nSide by side:")
    board2 = [[0] * 10 for _ in range(20)]
    for x in range(4, 10):
        board2[0][x] = 1
    print_side_by_side(board, board2)

    print("\nQueue and hold:")
    print_queue([2, 0, 4, 1, 5], hold=3)

    print("\nStats:")
    print_stats({"pieces": 42, "lines": 15, "attack": 23, "b2b": True, "combo": 3})
