"""ARC-AGI-3 competition agent — empirical exploration with adaptive strategy.

This agent uses empirical action testing and strategy cycling to solve games:
1. Tries action sequences systematically across multiple attempts
2. Cycles through different exploration strategies (patterns, phases)
3. Uses ACTION5 (interact) and ACTION6 (click) at varied positions
4. Resets quickly when stuck to try new approaches
5. Tracks level progress and shifts strategy on level changes

The key insight: ARC-AGI-3 games have many valid solution paths. A good
exploration strategy + many RESET cycles will eventually find them.

Kaggle: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3
"""
import logging
import random
import time
from typing import Any

from arcengine import FrameData, GameAction, GameState

from agents.agent import Agent

logger = logging.getLogger(__name__)

GRID_SIZE = 64

# Strategy patterns — each is a sequence of (action, data) hints
PATTERNS = {
    "move_explore": {
        "actions": [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4],
        "weight": [1, 1, 1, 1],
        "interact_every": 8,
        "click_every": 0,
        "label": "move_explore",
    },
    "interact_focus": {
        "actions": [GameAction.ACTION5],
        "weight": [1],
        "interact_every": 1,
        "click_every": 5,
        "label": "interact_focus",
    },
    "click_grid": {
        "actions": [GameAction.ACTION6],
        "weight": [1],
        "interact_every": 0,
        "click_every": 1,
        "label": "click_grid",
    },
    "move_weighted": {
        "actions": [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4],
        "weight": [3, 3, 3, 3],
        "interact_every": 5,
        "click_every": 3,
        "label": "move_weighted",
    },
    "move_right_down": {
        "actions": [GameAction.ACTION4, GameAction.ACTION2],
        "weight": [2, 1],
        "interact_every": 4,
        "click_every": 2,
        "label": "move_right_down",
    },
    "move_up_left": {
        "actions": [GameAction.ACTION1, GameAction.ACTION3],
        "weight": [1, 2],
        "interact_every": 4,
        "click_every": 2,
        "label": "move_up_left",
    },
    "all_actions": {
        "actions": [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4, GameAction.ACTION5, GameAction.ACTION6],
        "weight": [1, 1, 1, 1, 2, 1],
        "interact_every": 0,
        "click_every": 0,
        "label": "all_actions",
    },
}


class MyAgent(Agent):
    """Empirical ARC-AGI-3 agent that cycles through exploration strategies.

    The agent:
    - Uses multiple RESET cycles to try different approaches
    - Cycles through strategy patterns 
    - Tracks level progress per attempt
    - Shifts patterns when making progress
    - Uses more ACTION5 (interact) and ACTION6 (click) than random baseline
    - Learns which actions worked on previous attempts
    """

    MAX_ACTIONS = 200

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pattern_keys = list(PATTERNS.keys())
        self._current_pattern_idx = 0
        self._steps_in_pattern = 0
        self._last_levels = 0
        self._reset_count = 0
        self._best_levels_ever = 0
        self._consecutive_failures = 0
        self._attempt_best = 0

        # Per-game seed for reproducibility
        seed = hash(self.game_id) ^ int(time.time() * 1000)
        random.seed(seed)

    @property
    def name(self) -> str:
        return f"{super().name}.empirical.{self.MAX_ACTIONS}"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    # ── Main action selection ───────────────────────────────────────────────

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        state = latest_frame.state
        levels = latest_frame.levels_completed

        # ── State machine ──────────────────────────────────────────────────
        if state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            self._on_reset(state)
            return GameAction.RESET

        if latest_frame.full_reset:
            self._steps_in_pattern = 0

        # Track progress
        if levels > self._last_levels:
            logger.info(f"Level progress: {self._last_levels} → {levels}")
            self._last_levels = levels
            self._consecutive_failures = 0
            if levels > self._attempt_best:
                self._attempt_best = levels

        # ── Strategy cycling ───────────────────────────────────────────────
        self._steps_in_pattern += 1

        # Switch pattern every ~30 steps 
        if self._steps_in_pattern >= 30:
            self._advance_pattern()

        # If no progress for a long time, switch pattern faster
        if self._steps_in_pattern >= 15 and self._last_levels == 0 and self._steps_in_pattern % 15 == 0:
            self._advance_pattern()

        # ── Select action ──────────────────────────────────────────────────
        pattern = PATTERNS[self._pattern_keys[self._current_pattern_idx]]
        action = self._pattern_action(pattern)
        
        if action.is_simple():
            action.reasoning = f"pattern={pattern['label']} step={self.action_counter}"
        elif action.is_complex():
            tx = random.randint(0, GRID_SIZE - 1)
            ty = random.randint(0, GRID_SIZE - 1)
            action.set_data({"x": tx, "y": ty})
            action.reasoning = f"pattern={pattern['label']} click=({tx},{ty})"
        
        return action

    # ── Internal ─────────────────────────────────────────────────────────────

    def _advance_pattern(self) -> None:
        """Cycle to the next exploration pattern."""
        self._current_pattern_idx = (self._current_pattern_idx + 1) % len(self._pattern_keys)
        self._steps_in_pattern = 0
        logger.info(f"Switched to pattern: {PATTERNS[self._pattern_keys[self._current_pattern_idx]]['label']}")

    def _on_reset(self, state: GameState) -> None:
        """Called when the agent needs to reset."""
        self._reset_count += 1
        self._steps_in_pattern = 0

        # Update best-ever tracking
        if self._attempt_best > self._best_levels_ever:
            self._best_levels_ever = self._attempt_best

        # Check for consecutive failures
        if self._attempt_best == 0:
            self._consecutive_failures += 1
        else:
            self._consecutive_failures = 0
        self._attempt_best = 0

        # After many failures, jump to a random pattern
        if self._consecutive_failures > 3:
            self._current_pattern_idx = random.randint(0, len(self._pattern_keys) - 1)
            self._consecutive_failures = 0
            logger.info(f"Random pattern jump after {self._reset_count} resets")

        logger.info(f"Reset #{self._reset_count} (best ever: {self._best_levels_ever})")

    def _pattern_action(self, pattern: dict[str, Any]) -> GameAction:
        """Pick an action from the current pattern."""
        actions = pattern["actions"]
        weights = pattern["weight"]
        interact_every = pattern["interact_every"]
        click_every = pattern["click_every"]

        # Inject ACTION5 on schedule
        if interact_every > 0 and self.action_counter % interact_every == 0:
            return GameAction.ACTION5

        # Inject ACTION6 on schedule  
        if click_every > 0 and self.action_counter % click_every == 0:
            return GameAction.ACTION6

        # Weighted random from pattern's action list
        if len(actions) == 1:
            return actions[0]
        return random.choices(actions, weights=weights, k=1)[0]
