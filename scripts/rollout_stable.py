from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecFrameStack
from envs.dual_panda_lid_twist_env import DualPandaLidTwistEnv, EnvConfig
from pathlib import Path
import numpy as np
import sys

idx = sys.argv[1] if len(sys.argv) > 1 else "0"
fn = ""
if idx == "0":
    fn = "Vanilla"
elif idx == "1":
    fn = "BC"
elif idx == "2":
    fn = "FS4"
elif idx == "3":
    fn = "BC_FS4"
project_root = Path(__file__).resolve().parent.parent
# model_path = project_root / "training" / "logs/sac_dualarm_cap" / "sac_dualarm_cap_final"
# stats_path = project_root / "training" / "logs/sac_dualarm_cap" / "vecnormalize.pkl"
# model_path = project_root / "logs/sac_dualarm_cap/checkpoints/sac_dualarm_cap_900000_steps"
# model_path = project_root /"logs/sac_dualarm_cap" / "sac_pretrained"
# stats_path = project_root /"logs/sac_dualarm_cap" / "sac_pretrained_vecnormalize.pkl"
model_path = project_root /"stable/model" / f"{fn}_model"
stats_path = project_root /"stable/model" / f"{fn}_vecnormalize.pkl"
# model_path = project_root / "stable" / "sac_dualarm_cap_final"
# stats_path = project_root  / "stable" / "vecnormalize.pkl"

# 1. Setup Env wrapped in DummyVecEnv (required for VecNormalize)
cfg = EnvConfig(use_gui=True)
env = DummyVecEnv([lambda: DualPandaLidTwistEnv(cfg)])

# 2. Load the saved normalization statistics
# This ensures the model sees inputs with the same distribution as during training
if "FS4" in fn:
    env = VecFrameStack(env, n_stack=4)  # <--- Add this line
env = VecNormalize.load(stats_path.as_posix(), env)
env.training = False  # Important: Don't update stats during evaluation
env.norm_reward = True  # Reward normalization isn't needed for visualization

model = SAC.load(model_path.as_posix(), env=env)
obs = env.reset()
action, _ = model.predict(obs, deterministic=True)
print("Initial deterministic action:", action)

done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)

    # VecEnv step returns (obs, rewards, dones, infos)
    obs, reward, dones, info = env.step(action)
    
    # Extract single env done flag
    done = dones[0]

    # Optional: print debug info
    # print("Observation:", obs)

print(info)
env.close()