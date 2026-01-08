"""使用RSL-RL训练RL智能体的脚本 / Script to train RL agent with RSL-RL."""

"""首先启动Isaac Sim仿真器 / Launch Isaac Sim Simulator first."""

import argparse
import sys
import os
from datetime import datetime

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# -----------------------------
# 1. 解析命令行参数 / CLI parsing
# -----------------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=400, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=24000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--max_iterations", type=int, default=None, help="Maximum number of iterations to train.")
parser.add_argument("--save_interval", type=int, default=None, help="The number of iterations between saves")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--checkpoint_path", type=str, default=None, help="Relative path to checkpoint file.")

# 可选：显式指定 RL 训练设备（覆盖自动检测）
# Optional: explicitly set RL device (override auto detection)
parser.add_argument(
    "--rl_device",
    type=str,
    default=None,
    help="Device for RSL-RL training, e.g. 'cuda:0' or 'cpu'. If not set, auto-select.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args (这里面会加 Isaac 自己的 device / headless 等参数)
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

from rsl_rl.runner import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# 导入扩展以设置环境任务 / Import extensions to set up environment tasks
from bipedal_locomotion.utils.wrappers.rsl_rl import RslRlPpoAlgorithmMlpCfg

# -----------------------------
# 2. PyTorch 性能设置 / Torch perf
# -----------------------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def select_rl_device(rl_device_arg: str | None) -> str:
    """根据命令行和实际环境选择 RSL-RL 的 device（字符串形式）."""
    if rl_device_arg is not None:
        # 用户强制指定
        if rl_device_arg == "cpu":
            print("[INFO][RSL-RL] Using CPU as requested (--rl_device=cpu).")
            return "cpu"
        if rl_device_arg.startswith("cuda"):
            if torch.cuda.is_available():
                print(f"[INFO][RSL-RL] Using CUDA device from args: {rl_device_arg}")
                return rl_device_arg
            else:
                print(
                    "[WARN][RSL-RL] --rl_device was set to CUDA "
                    "but torch.cuda.is_available() is False. Falling back to CPU."
                )
                return "cpu"
        # 乱填就直接退回 CPU
        print(f"[WARN][RSL-RL] Unknown rl_device '{rl_device_arg}', falling back to auto selection.")
        rl_device_arg = None  # 继续走自动逻辑

    # 自动选择：优先 GPU，否则 CPU
    if torch.cuda.is_available():
        dev = "cuda:0"
        print(f"[INFO][RSL-RL] Auto-selected CUDA device: {dev}")
    else:
        dev = "cpu"
        print("[INFO][RSL-RL] CUDA not available, using CPU.")

    return dev


# @hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main():
    """使用RSL-RL智能体进行训练 / Train with RSL-RL agent."""
    # 解析环境配置 / Parse env config
    env_cfg: ManagerBasedRLEnvCfg|DirectRLEnvCfg = parse_env_cfg(
        task_name=args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs
    )
    agent_cfg: RslRlPpoAlgorithmMlpCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # 选择 RSL-RL 训练设备 / Select device for RL
    rl_device = select_rl_device(args_cli.rl_device)
    agent_cfg.device = rl_device

    # 打印当前设备信息 / Print device info
    print("========== Device Info ==========")
    print(f"[INFO] RSL-RL training device: {agent_cfg.device}")
    print(f"[INFO] torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        try:
            cur_dev = torch.cuda.current_device()
            print(f"[INFO] torch current device index: {cur_dev}")
            print(f"[INFO] torch device name: {torch.cuda.get_device_name(cur_dev)}")
        except Exception as e:
            print(f"[WARN] Failed to query current CUDA device: {e}")
    print("=================================\n")

    # 覆盖配置参数（如果从命令行提供）/ Override config parameters (if provided from command line)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.save_interval is not None:
        agent_cfg.save_interval = args_cli.save_interval
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed

    # 指定日志实验目录 / Specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    # 指定日志运行目录：{时间戳}_{运行名称} / Specify run directory: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # 创建 isaac 环境 / Create isaac environment
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    # 视频录制包装 / Wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # 如果是多智能体，转换为单智能体 / Convert multi-agent to single-agent if needed
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # 为 rsl-rl 包装环境 / Wrap environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # 创建 rsl-rl 运行器 / Create runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    # 在创建新的 log_dir 之前保存恢复路径 / Handle resume
    # 如果显式提供了 checkpoint_path，则强制打开 resume / Force resume when checkpoint_path is provided
    if args_cli.checkpoint_path is not None and not agent_cfg.resume:
        agent_cfg.resume = True
    if agent_cfg.resume:
        if args_cli.checkpoint_path is not None:
            resume_path = args_cli.checkpoint_path
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)
    
    

    # 设置环境种子 / Set env seed
    env.seed(agent_cfg.seed)

    # 保存配置 / Dump configs
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # 训练 / Train
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # 关闭环境 / Close env
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
