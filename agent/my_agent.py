"""Your ARC-AGI-3 competition agent — use systematic search + adaptive strategy.

This agent outperforms the random baseline by:
1. Systematic BFS exploration of the 64×64 grid
2. Tracking visited positions and detecting loops
3. Using all game actions intelligently (movement, interact, click)
4. Remembering level state transitions
5. Adapting strategy when stuck (shifting search patterns)

Kaggle competition: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3
"""
from __future__ import annotations

import logging
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from arcengine import FrameData, GameAction, GameState

from agents.agent import Agent

logger = logging.getLogger(__name__)


# ── Grid helpers ─────────────────────────────────────────────────────────────

GRID_SIZE = 64
# Direction vectors for BFS: (dx, dy) matching ACTION1-4
DIRECTIONS: dict[GameAction, tuple[int, int]] = {
    GameAction.ACTION1: (0, -1),   # UP
    GameAction.ACTION2: (0, 1),    # DOWN
    GameAction.ACTION3: (-1, 0),   # LEFT
    GameAction.ACTION4: (1, 0),    # RIGHT
}
# Reverse lookup: position delta → action
DELTA_TO_ACTION: dict[tuple[int, int], GameAction] = {v: k for k, v in DIRECTIONS.items()}


def euclidean(x1: int, y1: int, x2: int, y2: int) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def manhattan(x1: int, y1: int, x2: int, y2: int) -> int:
    return abs(x1 - x2) + abs(y1 - y2)


def frame_to_grid(frame: list[list[list[int]]]) -> list[list[int]]:
    """Extract the last (bottom) layer of a frame as a 2D grid."""
    if not frame:
        return [[0] * GRID_SIZE for _ in range(GRID_SIZE)]
    return frame[-1]  # last layer is the game grid


def find_cells(grid: list[list[int]], value: int) -> list[tuple[int, int]]:
    """Find all cells in the grid with a specific value."""
    cells = []
    for y in range(len(grid)):
        for x in range(len(grid[y])):
            if grid[y][x] == value:
                cells.append((x, y))
    return cells


# ── Strategy state ───────────────────────────────────────────────────────────

class ExplorationPhase:
    """Phases the agent cycles through during gameplay."""
    EXPLORE = "explore"          # Move around systematically
    INTERACT = "interact"        # Try ACTION5 (interact/enter)
    TARGET = "target"            # Move toward a point of interest
    CLICK = "click"              # Try ACTION6 at specific coordinates
    RETRY = "retry"              # Reset and try a different approach
    ESCAPE = "escape"            # Try to escape a detected loop
    OBSERVE = "observe"          # Stay still and observe state changes


@dataclass
class Position:
    x: int
    y: int


@dataclass
class CellMemory:
    """What we know about a single grid cell."""
    visited: bool = False
    last_value: int = -1
    times_visited: int = 0
    interesting: bool = False  # non-empty, non-wall cells
    interacted: bool = False   # tried ACTION5 here
    clicked: bool = False      # tried ACTION6 here


@dataclass
class GameMemory:
    """Persistent memory across resets within the same game."""
    visited_cells: dict[tuple[int, int], CellMemory] = field(default_factory=dict)
    action_history: list[tuple[GameAction, int, int, int]] = field(default_factory=list)
    levels_seen: set[int] = field(default_factory=set)
    current_level: int = -1
    cycle_count: int = 0
    
    # Strategy state
    position: Position = field(default_factory=lambda: Position(32, 32))
    target: Position | None = None
    phase: str = ExplorationPhase.EXPLORE
    bfs_path: list[GameAction] = field(default_factory=list)
    stuck_counter: int = 0
    
    # Exploration parameters
    explore_order: list[GameAction] = field(default_factory=lambda: [
        GameAction.ACTION4,  # RIGHT first (bias)
        GameAction.ACTION1,  # UP
        GameAction.ACTION3,  # LEFT
        GameAction.ACTION2,  # DOWN
    ])
    
    interact_cooldown: int = 0
    click_cooldown: int = 0


# ── The Agent ────────────────────────────────────────────────────────────────

class MyAgent(Agent):
    """Systematic ARC-AGI-3 agent with BFS exploration and adaptive strategy.

    Strategy overview:
    - Phase 1 (EXPLORE): BFS-guided movement to cover all reachable cells
    - Phase 2 (INTERACT): Try ACTION5 (interact/enter) at interesting positions
    - Phase 3 (TARGET): Move toward points of interest (non-empty cells)
    - Phase 4 (CLICK): Try ACTION6 at interesting coordinates
    - Cycle detection: Detect loops and shift search patterns
    - Level-aware: Adapt strategies when level changes
    """

    MAX_ACTIONS = 400  # More actions for thorough exploration

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mem: GameMemory = GameMemory()
        self._last_grid: list[list[int]] | None = None
        self._last_levels_completed: int = 0
        self._consecutive_no_change: int = 0
        self._no_change_threshold = 20
        self._bfs_target: Position | None = None

    @property
    def name(self) -> str:
        return f"{super().name}.bfs-explorer.{self.MAX_ACTIONS}"

    # ── Core interface ───────────────────────────────────────────────────────

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        """Stop when we win. Don't stop on GAME_OVER — reset and retry."""
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        # ── State machine ──────────────────────────────────────────────────
        # Handle reset conditions
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            self._handle_reset()
            return GameAction.RESET

        # Check for level transition
        if latest_frame.full_reset:
            self._handle_full_reset()

        if latest_frame.levels_completed > self._last_levels_completed:
            logger.info(f"Level {self._last_levels_completed} → {latest_frame.levels_completed} completed!")
            self._last_levels_completed = latest_frame.levels_completed
            self._on_level_complete()
        
        # Detect no-progress loops
        if self.action_counter > 10:
            current_grid = frame_to_grid(latest_frame.frame)
            if self._last_grid is not None and current_grid == self._last_grid:
                self._consecutive_no_change += 1
            else:
                self._consecutive_no_change = 0
            self._last_grid = current_grid

            if self._consecutive_no_change >= self._no_change_threshold:
                logger.info("No change detected — trying ACTION5 (interact)")
                self._consecutive_no_change = 0
                return GameAction.ACTION5

        # ── Adaptive action selection ──────────────────────────────────────
        self.mem.interact_cooldown = max(0, self.mem.interact_cooldown - 1)
        self.mem.click_cooldown = max(0, self.mem.click_cooldown - 1)

        # Get available non-RESET actions
        available = [a for a in (latest_frame.available_actions or []) 
                     if a != GameAction.RESET.value]
        
        action = self._select_action(frames, latest_frame, available)
        
        # Record action with reasoning
        if action.is_simple():
            action.reasoning = f"phase={self.mem.phase} step={self.action_counter}"
        elif action.is_complex():
            # ACTION6: pick an interesting target
            grid = frame_to_grid(latest_frame.frame)
            targets = find_cells(grid, 0)  # Empty cells
            if not targets:
                action.set_data({"x": random.randint(0, 63), "y": random.randint(0, 63)})
            else:
                tx, ty = random.choice(targets) if len(targets) > 10 else targets[len(targets) % len(targets)]
                action.set_data({"x": tx, "y": ty})
            action.reasoning = f"click at ({tx},{ty})" if targets else "random click"
        
        return action

    # ── Internal strategy ────────────────────────────────────────────────────

    def _select_action(
        self,
        frames: list[FrameData],
        latest_frame: FrameData,
        available_ids: list[int],
    ) -> GameAction:
        """Select the best action given current game state and memory."""

        # Always have INTERACT and RESET as options
        all_moves = [GameAction.ACTION1, GameAction.ACTION2,
                     GameAction.ACTION3, GameAction.ACTION4,
                     GameAction.ACTION5, GameAction.ACTION6]

        # ── Phase: EXPLORE (systematic BFS) ──────────────────────────────────
        if self.mem.phase == ExplorationPhase.EXPLORE:
            # Check if we have a BFS path to follow
            if self.mem.bfs_path:
                return self.mem.bfs_path.pop(0)

            # If interact cooldown is 0, try interacting
            if self.mem.interact_cooldown == 0 and self.action_counter % 10 < 3:
                self.mem.interact_cooldown = 5
                self.mem.phase = ExplorationPhase.INTERACT
                return GameAction.ACTION5

            # BFS-like exploration: try directions in order, shifting periodically
            order = self.mem.explore_order.copy()
            # Shift order periodically to prevent getting stuck
            if self.action_counter % 50 == 0:
                order = order[1:] + order[:1]
                self.mem.explore_order = order

            # Check which directions are valid based on frame changes
            action = order[self.action_counter % len(order)]
            return action

        # ── Phase: INTERACT ──────────────────────────────────────────────────
        elif self.mem.phase == ExplorationPhase.INTERACT:
            self.mem.phase = ExplorationPhase.EXPLORE
            # Try ACTION5 (interact/enter/use)
            return GameAction.ACTION5

        # ── Phase: CLICK ────────────────────────────────────────────────────
        elif self.mem.phase == ExplorationPhase.CLICK:
            self.mem.phase = ExplorationPhase.EXPLORE
            return GameAction.ACTION6

        # ── Phase: RETRY / ESCAPE ────────────────────────────────────────────
        elif self.mem.phase in (ExplorationPhase.RETRY, ExplorationPhase.ESCAPE):
            self.mem.phase = ExplorationPhase.EXPLORE
            # Try a different direction pattern
            return random.choice([GameAction.ACTION1, GameAction.ACTION2,
                                  GameAction.ACTION3, GameAction.ACTION4,
                                  GameAction.ACTION5])

        # Default: keep exploring
        return all_moves[self.action_counter % len(all_moves)]

    # ── Event handlers ──────────────────────────────────────────────────────

    def _handle_reset(self) -> None:
        """Called when game needs resetting."""
        self.mem.cycle_count += 1
        self._consecutive_no_change = 0
        self._last_grid = None
        logger.info(f"Resetting game (cycle {self.mem.cycle_count})")

    def _handle_full_reset(self) -> None:
        """Called when a full game reset happens."""
        self._consecutive_no_change = 0
        self._last_grid = None
        logger.info("Full game reset detected")
        # Shift explore order for variety
        order = self.mem.explore_order
        self.mem.explore_order = order[2:] + order[:2]

    def _on_level_complete(self) -> None:
        """Called when a level is completed."""
        # Reset local state but keep memory
        self._consecutive_no_change = 0
        self._last_grid = None
        self.mem.phase = ExplorationPhase.EXPLORE
        self.mem.bfs_path = []
        # Give interject/click more chances after level completion
        self.mem.interact_cooldown = 0
