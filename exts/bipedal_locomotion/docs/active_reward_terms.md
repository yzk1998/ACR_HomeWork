# 当前 RewardTermCfg 使用到的函数清单（bipedal_locomotion）

> 生成时间：2025-12-17
>
> 说明：本清单来自环境配置文件中的 `RewardsCfg`（`RewTerm(...)`）。
> - 这里列的是“当前配置里实际启用（未注释掉）”的 reward/penalty 项。
> - `weight > 0` 通常表示奖励，`weight < 0` 通常表示惩罚（最终含义仍取决于你的整体 reward 设计）。

## PF 配置
来源：exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/cfg/PF/limx_base_env_cfg.py

启用项（属性名 → `func`，`weight`，`params` 摘要）：
- keep_balance → `stay_alive`, weight=1.0
- rew_lin_vel_xy → `track_lin_vel_xy_exp`, weight=10.0, params: command_name=base_velocity, std=sqrt(0.1)
- rew_ang_vel_z → `track_ang_vel_z_exp`, weight=5.5, params: command_name=base_velocity, std=sqrt(0.2)
- pen_base_height → `base_com_height`, weight=-20.0, params: target_height=0.78
- pen_lin_vel_z → `lin_vel_z_l2`, weight=-0.8
- pen_ang_vel_xy → `ang_vel_xy_l2`, weight=-0.11
- pen_joint_torque → `joint_torques_l2`, weight=-0.00008
- pen_joint_accel → `joint_acc_l2`, weight=-2.5e-07
- pen_action_rate → `action_rate_l2`, weight=-0.03
- pen_joint_pos_limits → `joint_pos_limits`, weight=-2.0
- pen_joint_vel_l2 → `joint_vel_l2`, weight=-1e-03
- pen_joint_powers → `joint_powers_l1`, weight=-5e-04
- pen_undesired_contacts → `undesired_contacts`, weight=-0.5, params: sensor_cfg=contact_forces(body_names=[abad_.*, hip_.*, knee_.*, base_Link]), threshold=10
- pen_action_smoothness → `ActionSmoothnessPenalty`, weight=-0.066
- pen_flat_orientation → `flat_orientation_l2`, weight=-10.0
- pen_feet_distance → `feet_distance`, weight=-100, params: min_feet_distance=0.13, feet_links_name=[foot_[RL]_Link]
- pen_feet_regulation → `feet_regulation`, weight=-0.1, params: asset_cfg=robot(body_names=[foot_[RL]_Link]), base_height_target=0.65, foot_radius=0.03
- foot_landing_vel → `foot_landing_vel`, weight=-0.5, params: asset_cfg=robot(body_names=[foot_[RL]_Link]), sensor_cfg=contact_forces(body_names=[foot_[RL]_Link]), foot_radius=0.03, about_landing_threshold=0.08
- test_gait_reward → `GaitReward`, weight=1.0, params: tracking_contacts_shaped_force=-2.0, tracking_contacts_shaped_vel=-2.0, gait_force_sigma=25.0, gait_vel_sigma=0.25, kappa_gait_probs=0.05, command_name=gait_command, sensor_cfg=contact_forces(body_names=foot_.*), asset_cfg=robot(body_names=foot_.*)

## SF 配置
来源：exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/cfg/SF/limx_base_env_cfg.py

启用项：
- keep_balance → `stay_alive`, weight=1.0
- rew_lin_vel_xy → `track_lin_vel_xy_exp`, weight=2.5, params: command_name=base_velocity, std=sqrt(0.25)
- rew_ang_vel_z → `track_ang_vel_z_exp`, weight=1.0, params: command_name=base_velocity, std=sqrt(0.25)
- rew_keep_ankle_pitch_zero_in_air → `keep_ankle_pitch_zero_in_air`, weight=0.5, params: asset_cfg=robot, sensor_cfg=contact_forces(body_names=[ankle_[RL]_Link])
- pen_base_height → `base_com_height`, weight=-50.0, params: target_height=0.75
- pen_lin_vel_z → `lin_vel_z_l2`, weight=-10
- pen_ang_vel_xy → `ang_vel_xy_l2`, weight=-0.05
- pen_joint_torque → `joint_torques_l2`, weight=-0.00008
- pen_joint_accel → `joint_acc_l2`, weight=-1e-6
- pen_action_rate → `action_rate_l2`, weight=-0.5
- pen_joint_pos_limits → `joint_pos_limits`, weight=-2.0
- pen_undesired_contacts → `undesired_contacts`, weight=-0.5, params: sensor_cfg=contact_forces(body_names=[abad_.*, hip_.*, knee_.*, base_Link]), threshold=10
- pen_action_smoothness → `ActionSmoothnessPenalty`, weight=-0.15
- pen_flat_orientation → `flat_orientation_l2`, weight=-5.0
- pen_feet_distance → `feet_distance`, weight=-100, params: min_feet_distance=0.115, feet_links_name=[ankle_[RL]_Link]
- pen_feet_regulation → `feet_regulation`, weight=-0.2, params: asset_cfg=robot(body_names=[ankle_[RL]_Link]), base_height_target=0.75, foot_radius=0.03
- pen_foot_landing_vel → `foot_landing_vel`, weight=-0.15, params: asset_cfg=robot(body_names=[ankle_[RL]_Link]), sensor_cfg=contact_forces(body_names=[ankle_[RL]_Link]), foot_radius=0.03, about_landing_threshold=0.08
- pen_joint_power_l1 → `joint_powers_l1`, weight=-2e-5
- pen_joint_vel_l2 → `joint_vel_l2`, weight=-5.0e-05
- test_gait_reward → `GaitReward`, weight=1.0, params: tracking_contacts_shaped_force=-2.0, tracking_contacts_shaped_vel=-2.0, gait_force_sigma=25.0, gait_vel_sigma=0.25, kappa_gait_probs=0.05, command_name=gait_command, sensor_cfg=contact_forces(body_names=ankle_.*), asset_cfg=robot(body_names=ankle_.*)

## WF 配置
来源：exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/cfg/WF/limx_base_env_cfg.py

启用项：
- keep_balance → `stay_alive`, weight=1.0
- stand_still → `stand_still`, weight=-5.0
- rew_lin_vel_xy → `track_lin_vel_xy_exp`, weight=3.0, params: command_name=base_velocity, std=sqrt(0.2)
- rew_ang_vel_z → `track_ang_vel_z_exp`, weight=1.0, params: command_name=base_velocity, std=sqrt(0.25)
- rew_leg_symmetry → `leg_symmetry`, weight=0.5, params: asset_cfg=robot(body_names=wheel_.*), std=sqrt(0.5)
- rew_same_foot_x_position → `same_feet_x_position`, weight=-50, params: asset_cfg=robot(body_names=wheel_.*)
- pen_lin_vel_z → `lin_vel_z_l2`, weight=-0.3
- pen_ang_vel_xy → `ang_vel_xy_l2`, weight=-0.3
- pen_joint_torque → `joint_torques_l2`, weight=-0.00016
- pen_joint_accel → `joint_acc_l2`, weight=-1.5e-7
- pen_action_rate → `action_rate_l2`, weight=-0.3
- pen_non_wheel_pos_limits → `joint_pos_limits`, weight=-2.0, params: asset_cfg=robot(joint_names=(?!wheel_).*)
- undesired_contacts → `undesired_contacts`, weight=-0.25, params: sensor_cfg=contact_forces(body_names=[abad_.*, hip_.*, knee_.*, base_Link]), threshold=10
- pen_action_smoothness → `ActionSmoothnessPenalty`, weight=-0.03
- pen_flat_orientation_l2 → `flat_orientation_l2`, weight=-12.0
- pen_feet_distance → `feet_distance`, weight=-100, params: min_feet_distance=0.32, max_feet_distance=0.35, feet_links_name=[wheel_[RL]_Link]
- pen_base_height → `base_com_height`, weight=-30.0, params: target_height=0.80
- pen_joint_power_l1 → `joint_powers_l1`, weight=-2e-5
- pen_joint_vel_wheel_l2 → `joint_vel_l2`, weight=-5e-3, params: asset_cfg=robot(joint_names=wheel_.+)
- pen_vel_non_wheel_l2 → `joint_vel_l2`, weight=-0.03, params: asset_cfg=robot(joint_names=(?!wheel_).*)

## 函数来源（定义位置）
- 自定义（bipedal_locomotion）：exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py
  - `stay_alive`, `foot_landing_vel`, `joint_powers_l1`, `keep_ankle_pitch_zero_in_air`, `stand_still`
  - `feet_distance`, `leg_symmetry`, `same_feet_x_position`, `feet_regulation`, `base_com_height`
  - `GaitReward`, `ActionSmoothnessPenalty`
- IsaacLab 通用 MDP：IsaacLab/source/isaaclab/isaaclab/envs/mdp/rewards.py
  - `track_lin_vel_xy_exp`, `track_ang_vel_z_exp`, `lin_vel_z_l2`, `ang_vel_xy_l2`, `joint_torques_l2`, `joint_acc_l2`
  - `action_rate_l2`, `joint_pos_limits`, `joint_vel_l2`, `flat_orientation_l2`, `undesired_contacts`
