import numpy as np
import torch
import torch.nn as nn
import os

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]



class DQN(nn.Module):
    def __init__(self, in_dim=18, n_actions=5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value_stream = nn.Linear(128, 1)
        self.advantage_stream = nn.Linear(128, n_actions)

    def forward(self, x):
        f = self.shared(x)
        v = self.value_stream(f)
        a = self.advantage_stream(f)
        return v + (a - a.mean(dim=-1, keepdim=True))


_model = None


def _load_model():
    global _model
    if _model is not None:
        return _model

    model = DQN(18, len(ACTIONS))
    weight_path = os.path.join(os.path.dirname(__file__), "weights.pth")

    if os.path.exists(weight_path):
        try:
            state = torch.load(weight_path, map_location="cpu")

            if isinstance(state, dict):
                if "state_dict" in state:
                    state = state["state_dict"]
                elif "model_state_dict" in state:
                    state = state["model_state_dict"]

            model.load_state_dict(state, strict=False)
            print(" Weights loaded")

        except Exception as e:
            print(f"[WARNING] Weight loading failed: {e}")
    else:
        print("[WARNING] weights.pth not found")

    model.eval()
    _model = model
    return model


# ─────────────────────────────────────────────
# Exploration
# ─────────────────────────────────────────────
_step_counter = 0
_turn_steps = 0
_turn_dir = "L45"


def _explore(obs, rng):
    global _step_counter, _turn_steps, _turn_dir

    _step_counter += 1
    stuck = bool(obs[17])

    if _turn_steps > 0:
        _turn_steps -= 1
        return _turn_dir

    if stuck:
        _turn_steps = rng.integers(2, 5)
        _turn_dir = rng.choice(["L45", "R45"])
        _turn_steps -= 1
        return _turn_dir

    if _step_counter % 15 == 0:
        _turn_dir = rng.choice(["L45", "R45"])
        _turn_steps = rng.integers(2, 4)
        _turn_steps -= 1
        return _turn_dir

    return "FW"


# ─────────────────────────────────────────────
# Rule-based alignment
# ─────────────────────────────────────────────
def _approach(obs):
    if obs[16]:
        return "FW"

    if obs[4] or obs[5]:
        return "FW"

    if obs[2] or obs[3]:
        return "R22"

    if obs[6] or obs[7]:
        return "L22"

    if obs[0] or obs[1]:
        return "R45"

    if obs[8] or obs[9]:
        return "L45"

    return "FW"


# ─────────────────────────────────────────────
# Escape + Memory (NEW)
# ─────────────────────────────────────────────
_escape_mode = False
_escape_steps = 0
_escape_dir = "L45"

_avoid_mode = False
_avoid_steps = 0
_avoid_dir = "L45"


# ─────────────────────────────────────────────
# FINAL POLICY
# ─────────────────────────────────────────────
@torch.no_grad()
def policy(obs, rng=None):
    global _escape_mode, _escape_steps, _escape_dir
    global _avoid_mode, _avoid_steps, _avoid_dir

    if rng is None:
        rng = np.random.default_rng()

    obs = np.asarray(obs, dtype=np.float32).flatten()

    any_sensor = bool(obs[:16].any())
    ir_on = bool(obs[16])
    stuck = bool(obs[17])

    # ── ESCAPE (simulate backward)
    if stuck and not _escape_mode:
        _escape_mode = True
        _escape_steps = 6
        _escape_dir = rng.choice(["L45", "R45"])

        # Activate avoid memory
        _avoid_mode = True
        _avoid_steps = 15
        _avoid_dir = "R45" if _escape_dir == "L45" else "L45"

    if _escape_mode:
        if _escape_steps > 2:
            _escape_steps -= 1
            return _escape_dir
        elif _escape_steps > 0:
            _escape_steps -= 1
            return "FW"
        else:
            _escape_mode = False

    # ── AVOID WALL MEMORY
    if _avoid_mode:
        if _avoid_steps > 0:
            _avoid_steps -= 1

            if not any_sensor:
                return _avoid_dir
        else:
            _avoid_mode = False

    # ── EXPLORE
    if not any_sensor and not ir_on:
        return _explore(obs, rng)

    # ── GOAL BEHAVIOR
    if ir_on:
        return "FW"

    if obs[4] or obs[5]:
        _avoid_mode = False
        return "FW"

    # ── DQN
    model = _load_model()
    try:
        x = torch.from_numpy(obs).unsqueeze(0)
        q_values = model(x)
        action_idx = int(torch.argmax(q_values).item())
        action = ACTIONS[action_idx]

        # Prevent oscillation
        if action in ["L22", "R22"]:
            return _approach(obs)

        return action

    except Exception:
        return _approach(obs)