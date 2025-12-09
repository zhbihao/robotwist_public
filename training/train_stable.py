# training/train_sac.py

import os
from functools import partial
import sys

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecFrameStack
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.monitor import Monitor

# Import your env (adjust path if needed)
from envs.dual_arm_cap_env import DualArmCapEnv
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

def make_env(sim_backend: str = "pybullet", render_mode: str | None = None, use_gui: bool = True):
    """
    Factory for creating a single environment instance.
    SB3 expects a callable that returns a gym.Env.
    """
    def _init():
        # env = DualArmCapEnv(
        #     sim_backend=sim_backend,
        #     render_mode=render_mode,
        #     max_episode_steps=5000,
        # )
        # cfg = EnvConfig(use_gui=use_gui)
        cfg = EnvConfig(use_gui=use_gui)
        env = DualPandaLidTwistEnv(cfg)
        # env = DualArmCapEnv(cfg)
        env = Monitor(env)
        return env
    return _init


def main():
    flag_from_scratch = True if fn == "Vanilla" or fn == "FS4" else False
    log_dir = f"logs/sac_dualarm_cap_{fn}"
    os.makedirs(log_dir, exist_ok=True)

    # --------- Create vectorized env with normalization ----------
    # Use DummyVecEnv for CPU, you can switch to SubprocVecEnv later for speed.
    num_envs = 1  # increase if sim is cheap and you want parallelism

    env_fns = [make_env(sim_backend="pybullet", render_mode="human", use_gui=False) for _ in range(num_envs)]
    print(f"Creating {num_envs} environments...")
    vec_env = DummyVecEnv(env_fns)
    
    # Apply FrameStack to match the pretrained model's observation space (20 * 4 = 80)
    # vec_env = VecFrameStack(vec_env, n_stack=4)

    print("Done.")

    # LOAD the pretrained model instead of creating new
    pretrained_path = f"logs/sac_pretrained"
    pretrained_stats_path = f"logs/sac_pretrained_vecnormalize.pkl"

    # Normalize observations and rewards for stable training
    # IMPORTANT: Load stats BEFORE passing env to model.load()
    if not flag_from_scratch and os.path.exists(pretrained_path + ".zip") and os.path.exists(pretrained_stats_path):
        print("Loading pretrained VecNormalize stats...")
        vec_env = VecNormalize.load(pretrained_stats_path, vec_env)
        # IMPORTANT: Set training=False to freeze normalization stats during evaluation
        # This ensures the model sees the same normalized observations as during pretraining
        vec_env.training = True
        vec_env.norm_reward = True
    else:
        vec_env = VecNormalize(
            vec_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
        )

    # --------- SAC model ----------
    if not flag_from_scratch and os.path.exists(pretrained_path + ".zip"):
        print("Loading pretrained behavior cloning model...")
        model = SAC.load(pretrained_path, env=vec_env, tensorboard_log=log_dir)
        obs = vec_env.reset()
        action, _ = model.predict(obs, deterministic=True)
        print("Initial deterministic action (train_sac):", action)
        
        # IMPORTANT: SAC.load overwrites internal hyperparameters (lr, batch_size, etc.)
        # with those from the saved file. If you want to change them for RL fine-tuning:
        model.learning_rate = 1e-4
        model.batch_size = 512
        model.ent_coef = "auto"
        model.buffer_size = 300_000
        model.learning_starts = 10_000
        model.gamma = 0.995
        model.tau = 0.01
        model.train_freq = TrainFreq(5, TrainFrequencyUnit.EPISODE)
        model.gradient_steps = 5
    else:
        print("No pretrained model found, starting from scratch...")
        # model = SAC("MlpPolicy", vec_env, ...)
        model = SAC(
            "MlpPolicy",
            vec_env,
            verbose=1,
            device="auto",  # "cpu" on Intel mac; "cuda" on Ubuntu if available
            tensorboard_log=log_dir,
            # Some reasonable defaults; you will tune later
            learning_rate=3e-4,
            batch_size=256,
            buffer_size=1_000_000,
            learning_starts=1000,
            gamma=0.99,
            tau=0.005,
            train_freq=(1, "episode"),  # or (1, "step") depending on your preference
            gradient_steps=5,
            ent_coef="auto",
        )

    # --------- Checkpoints ----------
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,  # in environment steps
        save_path=os.path.join(log_dir, "checkpoints"),
        name_prefix="sac_dualarm_cap",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )

    total_timesteps = 1_000_000  # adjust based on performance / compute

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback],
        log_interval=10,
        progress_bar=True,
    )

    # Save final model and VecNormalize statistics
    model_path = os.path.join(log_dir, f"_{fn}_final")
    model.save(model_path)
    vec_env.save(os.path.join(log_dir, f"{fn}_vecnormalize.pkl"))

    print(f"Training finished. Model saved to: {model_path}")


if __name__ == "__main__":
    main()
