from dataclasses import dataclass
import numpy as np

@dataclass
class EnvConfig:
    use_gui: bool = True
    control_dt: float = 1.0 / 50.0        # policy control frequency ~50 Hz
    steps_per_second: int = 200        # physics sim steps per second
    sim_substeps: int = 4                 # physics substeps per control step
    max_steps: int = 1000                 # per episode
    action_scale: float = 0.005            # radians added to each joint / step
    ema_alpha: float = 0.05               # EMA smoothing on joint deltas

    # Reward weights
    w_twist: float = 50.0                  # reward per rad of lid rotation
    w_contact: float = 1.0                # contact reward scale
    w_work: float = 0.01                  # penalize large actions
    w_pose: float = 0.5                   # pose alignment term

    # Contact reward distance scaling
    contact_alpha: float = 50.0

    # Episode termination thresholds
    min_bottle_height: float = 0.0        # if bottle drops below, episode ends
    target_twist: float = np.pi/2     # 1 full rotation = "success" target