
> 文件来源：exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py
> 返回值形状均为 `(num_envs,)`，最终正负取决于 RewardTermCfg.weight（正为奖励，负为惩罚）。

## 存活与基本项
- **stay_alive**：恒 1 的存活奖励。

## 足部着陆与站立
- **foot_landing_vel(asset_cfg, sensor_cfg, foot_radius, about_landing_threshold)**：对“即将着陆且未接触”的足部下落速度 z 方向平方求和，惩罚重着地。
- **no_fly(sensor_cfg, threshold=1.0)**：恰好一只脚接触则 1，否则 0，可用于行进中保持单脚支撑。
- **no_contact(sensor_cfg)**：两脚都不触地则 1，否则 0，惩罚腾空。
- **foot/base 高度类**：
  - **feet_regulation(asset_cfg, foot_radius, base_height_target)**：足部越低，横向速度惩罚权重越大；鼓励低足时减速稳态。
  - **base_height_rough_l2(target_height, sensor_cfg, asset_cfg)**：使用射线测地，基座高度偏差平方（对无效射线做了 nan/inf 防护）。
  - **base_com_height(target_height, asset_cfg, sensor_cfg=None)**：基座高度与目标差的绝对值；可用传感器调整目标高度以适配地形。

## 姿态/形态对称与脚位
- **feet_distance(asset_cfg, feet_links_name, min_feet_distance, max_feet_distance)**：双脚平面距离低于最小或高于最大都会产生惩罚，超出部分裁剪到 1。
- **nominal_foot_position(command_name, base_height_target, asset_cfg, std)**：将足端位置转到机体系，取两脚中心高度误差，指数衰减奖励，鼓励维持期望高度。
- **leg_symmetry(std, asset_cfg)**：机体系下两脚 y 向对称性误差，指数衰减奖励，鼓励对称摆动。
- **same_feet_x_position(asset_cfg)**：机体系下两脚 x 差的绝对值；原注释为“调节 abad 关节”，目前直接返回距离（常配负权重惩罚）。
- **lateral_crossing_alignment(asset_cfg, base_velocity_command, min_spacing, max_spacing, max_speed, spacing_std)**：横向间距随速度命令线性放大，按偏差做指数奖励。
- **fore_aft_spacing_alignment(asset_cfg, base_velocity_command, min_sep, max_sep, max_speed, sep_std)**：前后间距随前向速度命令放大，按偏差做指数奖励。

## 关节能耗与平滑
- **joint_powers_l1(asset_cfg)**：|力矩 × 角速度| 求和，鼓励能效（常配负权）。
- **ActionSmoothnessPenalty**：二阶差分 `(a_t - 2 a_{t-1} + a_{t-2})^2` 求和，前两步及 episode 前 3 步不罚，鼓励动作连续性。

## 步态时序与对称
- **unbalance_feet_air_time(sensor_cfg)**：足端空中时间的方差，惩罚左右支撑时间不平衡。
- **unbalance_feet_height(sensor_cfg)**：足端最高高度的方差，惩罚左右摆动高度不平衡。
- **keep_ankle_pitch_zero_in_air(asset_cfg, sensor_cfg, force_threshold=2.0, pitch_scale=0.2)**：对最近两帧无接触的脚踝俯仰绝对值做指数衰减奖励，鼓励腾空时脚踝回正。

## 速度/命令关联
- **stand_still(lin_threshold=0.05, ang_threshold=0.05, asset_cfg)**：当速度命令接近 0 时，惩罚实际线/角速度的绝对值，鼓励停驻。
- **step_frequency_speed_correlation(speed_command_name, gait_command_name, min_freq, max_freq, max_speed, freq_std=0.5)**：将速度命令映射到期望步频区间，与 gait 命令中当前步频偏差做指数奖励，鼓励步频随速度放大。

## 复杂步态奖励类
- **GaitReward**（ManagerTermBase）：根据步态命令生成期望接触序列，并对力/速度匹配度打分。
  - 期望接触：由命令 (freq, offset, duration) 生成脚相位，使用正态分布 CDF 平滑 (kappa_gait_probs)。
  - 力奖励 `_compute_force_reward`：若 force_scale<0，惩罚非期望接触的接触力；否则奖励期望接触时的力（指数衰减）。
  - 速度奖励 `_compute_velocity_reward`：若 vel_scale<0，惩罚支撑相的脚速；否则奖励摆动相的脚速（指数衰减）。
  - 最终奖励：力项与速度项求和。

## 参数与单位提示
- 线速度 m/s，角速度 rad/s，力矩 N·m，力 N，角度 rad，高度 m。
- 足端索引通过 SceneEntityCfg.body_ids 或 feet_links_name 查找；命令由 env.command_manager 提供。
- 所有函数返回未加权值，需在 RewardTermCfg.weight 中设定正负权重。

## 配置建议（示例思路）
- 轻着陆：foot_landing_vel（负权），keep_ankle_pitch_zero_in_air（正权）。
- 稳定支撑：no_contact（负权），no_fly（视步态需求设正权或负权）。
- 形态对称：leg_symmetry、unbalance_feet_air_time、unbalance_feet_height（负权）。
- 能耗与平滑：joint_powers_l1、ActionSmoothnessPenalty（负权）。
- 步态命令一致性：GaitReward、step_frequency_speed_correlation、lateral/fore_aft_spacing_alignment 配合速度/步态命令使用。
