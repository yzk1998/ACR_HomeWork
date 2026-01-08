import argparse
import os

from isaaclab.app import AppLauncher

import gymnasium as gym
import torch



# local imports
import cli_args  # isort: skip


def parse_args():
    parser = argparse.ArgumentParser(description="Keyboard teleop for a trained RSL-RL policy (single env).")
    parser.add_argument("--task", type=str, required=True, help="Name of the task.")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to the policy checkpoint.")
    parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
    parser.add_argument("--video", action="store_true", default=False, help="Record video.")
    parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
    parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric.")

    # append RSL-RL args + AppLauncher args (device, experience, etc.)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.video:
        args.enable_cameras = True
    return args


def clamp_command(cmd: torch.Tensor, ranges) -> torch.Tensor:
    """Clamp keyboard command to command ranges."""
    cmd[:, 0] = torch.clamp(cmd[:, 0], min=ranges.lin_vel_x[0], max=ranges.lin_vel_x[1])
    cmd[:, 1] = torch.clamp(cmd[:, 1], min=ranges.lin_vel_y[0], max=ranges.lin_vel_y[1])
    cmd[:, 2] = torch.clamp(cmd[:, 2], min=ranges.ang_vel_z[0], max=ranges.ang_vel_z[1])
    return cmd


def main():
    args = parse_args()

    # launch omniverse app first so isaacsim.* modules (keyboard, etc.) are available
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # defer imports that depend on isaac sim extensions until after AppLauncher sets up python paths
    from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
    from isaaclab.envs import DirectMARLEnv, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
    from isaaclab.utils.dict import print_dict
    from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runner import OnPolicyRunner
    import bipedal_locomotion  # noqa: F401  # register tasks after paths are set

    # parse env/agent cfg
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(task_name=args.task, device=args.device, num_envs=1)
    env_cfg.scene.num_envs = 1
    agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
    agent_cfg.seed = args.seed if args.seed is not None else agent_cfg.seed
    agent_cfg.num_envs = 1

    # resolve checkpoint
    if args.checkpoint_path is None:
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    else:
        resume_path = args.checkpoint_path
    log_dir = os.path.dirname(resume_path)

    # create env
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play_keyboard"),
            "step_trigger": lambda step: step == 0,
            "video_length": args.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording video.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # handle MARL wrapper if present
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for RSL-RL
    env = RslRlVecEnvWrapper(env)

    # load policy
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    encoder = runner.get_inference_encoder(device=env.unwrapped.device)

    # keyboard device (scale sensitivities close to command limits)
    vel_ranges = env.unwrapped.command_manager.get_term("base_velocity").cfg.ranges
    keyboard = Se2Keyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=vel_ranges.lin_vel_x[1],
            v_y_sensitivity=vel_ranges.lin_vel_y[1],
            omega_z_sensitivity=vel_ranges.ang_vel_z[1],
        )
    )
    cmd_term = env.unwrapped.command_manager.get_term("base_velocity")
    cmd_term.is_standing_env[:] = False
    cmd_term.is_heading_env[:] = False
    cmd_term.time_left[:] = 1e9  # 避免自动重采样覆盖键盘输入

    # reset env + buffers
    obs, obs_dict = env.get_observations()
    obs_history = obs_dict["observations"].get("obsHistory").flatten(start_dim=1)
    commands = obs_dict["observations"].get("commands")

    print("[INFO] Use arrow keys / numpad (8/2/4/6) for x,y, Z/X for yaw, L to reset cmd.")

    while simulation_app.is_running():
        # update command from keyboard
        kb_cmd = keyboard.advance().unsqueeze(0).to(env.unwrapped.device)
        cmd_term.vel_command_b[:] = clamp_command(kb_cmd, vel_ranges)
        cmd_term.is_standing_env[:] = False
        cmd_term.is_heading_env[:] = False

        with torch.inference_mode():
            est = encoder(obs_history)
            actions = policy(torch.cat((est, obs, commands), dim=-1).detach())
            obs, _, _, infos = env.step(actions)
            obs_history = infos["observations"].get("obsHistory").flatten(start_dim=1)
            commands = infos["observations"].get("commands")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
