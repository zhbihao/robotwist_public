import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from pathlib import Path
import sys

# Adjust path to import envs
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from envs.dual_panda_lid_twist_env import DualPandaLidTwistEnv, EnvConfig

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

def collect_expert_data(env, n_episodes=50):
    """
    Runs the hard-coded sine-wave policy from the env file to generate training data.
    """
    expert_obs = []
    expert_actions = []

    # Detect if we are using a SB3 VecEnv
    is_vec_env = isinstance(env, VecEnv)

    # Determine control_dt
    if is_vec_env:
        # VecEnv wraps the actual env, need to fetch attribute via get_attr
        dt = env.get_attr("cfg")[0].control_dt
    else:
        dt = env.cfg.control_dt

    print(f"Collecting {n_episodes} episodes of expert data...")

    for _ in range(n_episodes):
        if is_vec_env:
            obs = env.reset()
            # VecEnv returns (n_envs, obs_dim), we take the first one since n_envs=1
            obs = obs[0]
        else:
            obs, _ = env.reset()
            
        done = False
        t = 0.0

        while not done:
            # Replicating the scripted policy from your environment file
            a = np.zeros(14, dtype=np.float32)
            # small oscillation on right wrist joints (indices 7+5 and 7+6)
            a[5] = -0.1 * np.sin(2.0 * np.pi * 0.125 * t)
            a[6] = -0.1 * np.cos(2.0 * np.pi * 0.125 * t)
            a[7 + 5] = 0.3 * np.sin(2.0 * np.pi * 0.125 * t)
            a[7 + 6] = 0.3 * np.cos(2.0 * np.pi * 0.125 * t)

            # Record data
            expert_obs.append(obs)
            expert_actions.append(a)

            if is_vec_env:
                # VecEnv step requires (n_envs, action_dim) input
                # and returns (obs, rewards, dones, infos)
                obs_vec, _, dones, _ = env.step(np.array([a]))
                obs = obs_vec[0]
                done = dones[0]
            else:
                obs, _, terminated, truncated, _ = env.step(a)
                done = terminated or truncated

            t += dt

    return np.array(expert_obs), np.array(expert_actions)


def pretrain_agent(model, observations, actions, epochs=100, batch_size=64, lr=1e-3):
    """
    Supervised learning loop to train the SAC Actor network using behavior cloning.
    Uses the actor's forward method to get actions and trains them to match expert actions.
    """
    # Convert numpy arrays to PyTorch tensors
    obs_tensor = torch.as_tensor(observations, dtype=torch.float32).to(model.device)
    act_tensor = torch.as_tensor(actions, dtype=torch.float32).to(model.device)

    dataset = TensorDataset(obs_tensor, act_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Access the actor network within the SAC policy
    actor = model.policy.actor
    optimizer = optim.Adam(actor.parameters(), lr=lr)
    criterion = nn.MSELoss()

    actor.train()

    print(f"Starting pretraining for {epochs} epochs...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_obs, batch_act in dataloader:
            optimizer.zero_grad()

            # Use the actor's forward method which handles the full distribution
            # and applies tanh squashing to get actions in [-1, 1]
            mean_actions, log_std, kwargs = actor.get_action_dist_params(batch_obs)

            # Create the distribution and sample deterministically (use mean)
            # This matches what happens during model.predict(..., deterministic=True)
            action_dist = actor.action_dist.proba_distribution(mean_actions, log_std)
            actions_pred = action_dist.mode()  # Get the mean action (deterministic)

            loss = criterion(actions_pred, batch_act)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(dataloader):.6f}")

    print("Pretraining complete.")
    return model


def main():
    # 1. Setup Environment
    cfg = EnvConfig(use_gui=False)  # Headless for data collection

    # Create log directory for monitor
    log_dir = project_root / "logs/"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Wrap in Monitor first, then DummyVecEnv and VecNormalize to match training script
    env = DummyVecEnv([lambda: Monitor(DualPandaLidTwistEnv(cfg), str(log_dir))])
    # Stack 4 frames to capture velocity/direction info
    if "FS4" in fn:
        env = VecFrameStack(env, n_stack=4)
        
    # if "BC" in fn:
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # 2. Collect Data
    obs_data, act_data = collect_expert_data(env, n_episodes=50)
    print(f"Collected {len(obs_data)} samples.")

    # 3. Initialize SAC Model
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        device="auto"
    )

    # 4. Pretrain (Behavior Cloning)
    model = pretrain_agent(model, obs_data, act_data, epochs=200, batch_size=256, lr=1e-3)

    # 5. Save Pretrained Model
    save_path = project_root / "logs/sac_pretrained"
    model.save(save_path)

    # IMPORTANT: Save the normalization stats!
    env.save(str(project_root / "logs/sac_pretrained_vecnormalize.pkl"))

    print(f"Model saved to {save_path}.zip")

    # 6. (Optional) Continue with normal RL training


if __name__ == "__main__":
    main()