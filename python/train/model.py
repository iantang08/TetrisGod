"""Neural network models for Tetris bot training.

Provides value and policy networks for guiding beam search.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ResidualBlock(nn.Module):
    """Residual block with two convolutions."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class TetrisNet(nn.Module):
    """Combined value and policy network for Tetris.

    Architecture:
    - Convolutional tower for board features
    - FC layers for scalar features
    - Combined representation
    - Value head (win probability)
    - Policy head (move scores)
    """

    def __init__(
        self,
        board_channels: int = 2,
        scalar_features: int = 64,
        conv_channels: int = 128,
        num_residual: int = 6,
        fc_size: int = 256,
        action_size: int = 560,  # 7 pieces * 4 rotations * 10 columns * 2 hold
    ):
        super().__init__()

        self.board_channels = board_channels
        self.scalar_features = scalar_features
        self.action_size = action_size

        # Board feature extraction
        self.input_conv = nn.Sequential(
            nn.Conv2d(board_channels, conv_channels, 3, padding=1),
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(),
        )

        # Residual tower
        self.residual_tower = nn.Sequential(
            *[ResidualBlock(conv_channels) for _ in range(num_residual)]
        )

        # Board feature size after conv: channels * 20 * 10
        self.board_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_channels * 20 * 10, fc_size),
            nn.ReLU(),
        )

        # Scalar feature processing
        self.scalar_fc = nn.Sequential(
            nn.Linear(scalar_features, fc_size // 2),
            nn.ReLU(),
            nn.Linear(fc_size // 2, fc_size // 2),
            nn.ReLU(),
        )

        # Combined processing
        combined_size = fc_size + fc_size // 2
        self.combined_fc = nn.Sequential(
            nn.Linear(combined_size, fc_size),
            nn.ReLU(),
            nn.Linear(fc_size, fc_size),
            nn.ReLU(),
        )

        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(fc_size, fc_size // 2),
            nn.ReLU(),
            nn.Linear(fc_size // 2, 1),
            nn.Tanh(),  # Output in [-1, 1]
        )

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(fc_size, fc_size),
            nn.ReLU(),
            nn.Linear(fc_size, action_size),
        )

    def forward(
        self,
        board: torch.Tensor,
        scalars: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            board: Board tensor of shape (batch, channels, 20, 10)
            scalars: Scalar features of shape (batch, scalar_features)

        Returns:
            value: Win probability in [-1, 1], shape (batch, 1)
            policy: Action logits, shape (batch, action_size)
        """
        # Board features
        x = self.input_conv(board)
        x = self.residual_tower(x)
        board_features = self.board_fc(x)

        # Scalar features
        scalar_features = self.scalar_fc(scalars)

        # Combine
        combined = torch.cat([board_features, scalar_features], dim=1)
        features = self.combined_fc(combined)

        # Outputs
        value = self.value_head(features)
        policy = self.policy_head(features)

        return value, policy

    def value_only(
        self,
        board: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        """Get only value output (faster for pure evaluation)."""
        x = self.input_conv(board)
        x = self.residual_tower(x)
        board_features = self.board_fc(x)
        scalar_features = self.scalar_fc(scalars)
        combined = torch.cat([board_features, scalar_features], dim=1)
        features = self.combined_fc(combined)
        return self.value_head(features)


class SmallTetrisNet(nn.Module):
    """Smaller network for faster inference."""

    def __init__(self):
        super().__init__()

        # Simple conv for board
        self.board_conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 20 * 10, 256),
            nn.ReLU(),
        )

        # Scalars
        self.scalar_fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # Combined
        self.combined = nn.Sequential(
            nn.Linear(256 + 64, 128),
            nn.ReLU(),
        )

        # Value
        self.value_head = nn.Sequential(
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        board: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        board_features = self.board_conv(board)
        scalar_features = self.scalar_fc(scalars)
        combined = torch.cat([board_features, scalar_features], dim=1)
        features = self.combined(combined)
        return self.value_head(features)


def state_to_tensor(state_dict: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert game state dictionary to network input tensors.

    Args:
        state_dict: Dictionary containing:
            - my_board: 20x10 binary array
            - opp_board: 20x10 binary array (optional)
            - combo: int
            - b2b: bool
            - incoming_soon: int
            - max_height: int
            - holes: int
            - queue: list of piece indices
            - hold: piece index or None

    Returns:
        board: Tensor of shape (2, 20, 10)
        scalars: Tensor of shape (64,)
    """
    # Board channels
    board = torch.zeros(2, 20, 10)

    if "my_board" in state_dict:
        my_board = state_dict["my_board"]
        for y in range(20):
            for x in range(10):
                if my_board[y][x]:
                    board[0, y, x] = 1.0

    if "opp_board" in state_dict:
        opp_board = state_dict["opp_board"]
        for y in range(20):
            for x in range(10):
                if opp_board[y][x]:
                    board[1, y, x] = 1.0

    # Scalar features
    scalars = torch.zeros(64)
    scalars[0] = state_dict.get("combo", 0) / 20.0
    scalars[1] = 1.0 if state_dict.get("b2b", False) else 0.0
    scalars[2] = state_dict.get("incoming_soon", 0) / 10.0
    scalars[3] = state_dict.get("max_height", 0) / 20.0
    scalars[4] = state_dict.get("holes", 0) / 10.0
    scalars[5] = state_dict.get("bumpiness", 0) / 20.0

    # Queue encoding (one-hot for each position)
    queue = state_dict.get("queue", [])
    for i, piece_idx in enumerate(queue[:5]):
        if i < 5 and piece_idx is not None:
            scalars[6 + i * 7 + piece_idx] = 1.0

    # Hold encoding
    hold = state_dict.get("hold")
    if hold is not None:
        scalars[41 + hold] = 1.0

    return board, scalars


def action_to_index(piece: int, rotation: int, x: int, hold: bool) -> int:
    """Convert action to policy index.

    Args:
        piece: Piece index (0-6)
        rotation: Rotation state (0-3)
        x: X position (0-9)
        hold: Whether hold was used

    Returns:
        Index into policy output (0-559)
    """
    hold_offset = 280 if hold else 0
    return hold_offset + piece * 40 + rotation * 10 + x


def index_to_action(index: int) -> Tuple[int, int, int, bool]:
    """Convert policy index back to action.

    Returns:
        (piece, rotation, x, hold)
    """
    hold = index >= 280
    if hold:
        index -= 280

    piece = index // 40
    index %= 40
    rotation = index // 10
    x = index % 10

    return piece, rotation, x, hold


class MoveScorer(nn.Module):
    """Network that scores individual moves given state and move features.

    Alternative to fixed action space - scores each generated move.
    """

    def __init__(self, state_size: int = 256, move_size: int = 32):
        super().__init__()

        # State encoder (shared with TetrisNet)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # Move encoder
        self.move_encoder = nn.Sequential(
            nn.Linear(move_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # Score head
        self.score_head = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        state_features: torch.Tensor,
        move_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score a batch of moves.

        Args:
            state_features: (batch, state_size)
            move_features: (batch, move_size)

        Returns:
            scores: (batch, 1)
        """
        state_enc = self.state_encoder(state_features)
        move_enc = self.move_encoder(move_features)
        combined = torch.cat([state_enc, move_enc], dim=1)
        return self.score_head(combined)


if __name__ == "__main__":
    # Test models
    print("Testing TetrisNet...")
    model = TetrisNet()
    board = torch.randn(4, 2, 20, 10)
    scalars = torch.randn(4, 64)
    value, policy = model(board, scalars)
    print(f"Value shape: {value.shape}")  # (4, 1)
    print(f"Policy shape: {policy.shape}")  # (4, 560)

    print("\nTesting SmallTetrisNet...")
    small = SmallTetrisNet()
    value = small(board, scalars)
    print(f"Value shape: {value.shape}")  # (4, 1)

    print("\nTesting state conversion...")
    state = {
        "my_board": [[0] * 10 for _ in range(20)],
        "combo": 3,
        "b2b": True,
        "incoming_soon": 4,
        "max_height": 8,
        "holes": 2,
        "queue": [0, 1, 2, 3, 4],
        "hold": 5,
    }
    b, s = state_to_tensor(state)
    print(f"Board shape: {b.shape}")  # (2, 20, 10)
    print(f"Scalars shape: {s.shape}")  # (64,)

    print("\nAll tests passed!")
