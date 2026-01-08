# LimX Point Foot – `rewards.py` 读码笔记（整理版）

> 适用文件：`exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/mdp/rewards.py`
>
> 目标：把各个 reward/penalty 的输入张量、坐标系、计算逻辑、常见参数含义整理成一份可快速查阅的文档。

---

## 1. 总览：Manager-based RL 中 reward 如何接起来

在 IsaacLab 的 manager-based RL 里：

- 每个 reward 函数本质都是：
  - 输入：`env` +（可选）`asset_cfg`/`sensor_cfg`/其他参数
  - 输出：形状为 `(num_envs,)` 的 `torch.Tensor`（每个并行环境一个标量）
- 在环境 cfg 里通过 `RewardTermCfg(func=mdp.xxx, params={...})` 把函数和参数绑定起来。
- `SceneEntityCfg` 负责把 `body_names/joint_names` 等正则匹配解析成 `body_ids/joint_ids`（运行时 resolve）。

---

## 2. 坐标系与常见张量形状

### 2.1 world frame vs base frame

- 后缀 `_w`：world frame（世界坐标系）
- 后缀 `_b`：base/body frame（机体坐标系，通常以 root link 为基座）

### 2.2 常见形状

- `asset.data.root_link_quat_w`: `(num_envs, 4)`
- `asset.data.root_link_state_w[:, :3]`（base 位置）: `(num_envs, 3)`
- `asset.data.body_link_pos_w[:, body_ids]`（脚位置）: `(num_envs, num_bodies, 3)`
  - 双足常见 `num_bodies = 2`

### 2.3 关键操作：`quat_apply_inverse(base_quat, feet_pos_w - base_pos)`

这一步做的是把“脚相对 base 的位移向量”从 world 表达转成 base 表达。

- `feet_pos_w - base_pos`
  - 做平移：得到从 base 指向 foot 的位移向量
  - **仍然以 world 轴表示**
- `math_utils.quat_apply_inverse(base_quat, v_w)`
  - 对向量应用 base 姿态的逆旋转：

\[
\mathbf{v}_b = R(q_{wb})^\top \mathbf{v}_w
\]

- 输出 `feet_pos_b`：在 base frame 下的 (x, y, z)

> 为什么要转到 base frame？
>
> 因为很多几何约束（左右对称、步宽、前后间距）应该与机器人朝向无关，在 base frame 下更稳定。

### 2.4 `unsqueeze + expand` 的目的

例如：

```python
base_quat = root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
base_pos  = root_link_state_w[:, :3].unsqueeze(1).expand(-1, 2, -1)
```

- `unsqueeze(1)`：在“脚的维度”插入一个长度为 1 的维度
- `expand(-1, 2, -1)`：把同一个 base 姿态/位置广播到两只脚

> 若想更通用（不写死双足），可以用 `feet_pos_w.shape[1]` 替代 `2`。

---

## 3. 为什么 reward 常用 `exp(-error^2/std^2)`

很多项使用类似：

\[
r = \exp\left(-\frac{e^2}{\mathrm{std}^2}\right)
\]

优点：

- 输出自然落在 `(0, 1]`：误差为 0 时 reward=1；误差大时趋近 0
- 平滑且梯度友好
- `std` 直观可调：`e = std` 时 `r = exp(-1) ≈ 0.37`

### `std` 经验取值（单位与误差一致，这里通常是米）

以“左右对称/横向误差”为例（米）：

- 很严格（毫米～厘米）：`std ≈ 0.005 ~ 0.02`
- 常见起点（厘米级）：`std ≈ 0.02 ~ 0.08`
- 宽松（允许明显偏差）：`std ≈ 0.08 ~ 0.15`

反推公式（想在误差 `e0` 时 reward 为 `r0`）：

\[
\mathrm{std} = \frac{e_0}{\sqrt{-\ln(r_0)}}
\]

---

## 4. 函数逐项整理

> 约定：本节默认输出 shape 为 `(num_envs,)`。

### 4.1 `stay_alive(env)`

- 作用：存活奖励（常数项）
- 返回：全 1

公式：

\[
r = 1
\]

权重（`limx_base_env_cfg.py`）：1.0

### 4.2 `foot_landing_vel(env, asset_cfg, sensor_cfg, foot_radius, about_landing_threshold)`

意图：惩罚“即将落地时脚的下落速度过大”，鼓励轻柔着陆。

关键逻辑：

- `z_vels = body_lin_vel_w[..., 2]`：脚的 z 方向速度
- `contacts = net_forces_w[..., 2] > 0.1`：接触判定
- `foot_heights = clip(body_pos_w[..., 2] - foot_radius, 0, 1)`：近似的离地高度
- `about_to_land = (foot_heights < thr) & (~contacts) & (z_vels < 0)`：低高度、无接触、向下运动
- 用 `torch.where` 保留 about_to_land 区域的 z_vels，其余置 0
- `sum(square(...), dim=1)`：对两只脚汇总成每 env 标量

公式（脚索引 \(i\)）：

\[
h_i = \mathrm{clip}(z_i - r_{\text{foot}}, 0, 1),\quad
I_i = \mathbb{1}[h_i < \text{thr}]\cdot\mathbb{1}[\neg \text{contact}_i]\cdot\mathbb{1}[v_{z,i}<0]
\]
\[
r = \sum_i (I_i\, v_{z,i})^2
\]

权重（`limx_base_env_cfg.py`）：-0.5

### 4.3 `joint_powers_l1(env, asset_cfg=SceneEntityCfg("robot"))`

意图：能耗惩罚（功率的 L1 范数）。

- 功率近似：`P = torque * joint_vel`
- 返回：`sum(abs(applied_torque * joint_vel), dim=1)`

公式：

\[
r = \sum_j \left|\tau_j\, \dot{q}_j\right|
\]

权重（`limx_base_env_cfg.py`）：-5e-04

> 注意：这不是在“求力矩”，而是用仿真已有的 `applied_torque` 和 `joint_vel` 构造能耗项。

### 4.4 `no_fly(env, sensor_cfg, threshold=1.0)`

意图：奖励“只有一只脚接触地面”（抑制双脚同时腾空的某些步态/鼓励交替支撑）。

- 从 `net_forces_w_history[:, 0, :, 2]` 取最新（或指定 buffer）接触力
- `contacts = force_z > threshold`
- `single_contact = sum(contacts) == 1`
- 返回 `1.0 * single_contact`（布尔转 float）

公式：

\[
c_i = \mathbb{1}[F_{z,i} > \text{threshold}],\quad
r = \mathbb{1}\left[\sum_i c_i = 1\right]
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.5 `unbalance_feet_air_time(env, sensor_cfg)`

意图：惩罚左右脚“空中时间 last_air_time”的不平衡。

- `torch.var(last_air_time[:, feet_ids], dim=-1)`

公式：

\[
r = \mathrm{Var}(t_{\text{air},i})
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.6 `unbalance_feet_height(env, sensor_cfg)`

意图：用传感器位置（而不是 asset body_pos）衡量脚高度，并惩罚两脚最高高度的不一致。

- `feet_positions = contact_sensor.data.pos_w[:, feet_ids]`
- 若 `None` 返回 0
- `max` 后做 `var`

公式：

\[
h_i = z_i,\quad
h_{\max} = \max_i h_i,\quad
r = \mathrm{Var}(h_{\max})
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.7 `feet_distance(env, asset_cfg=..., feet_links_name=["foot_[RL]_Link"], min_feet_distance=0.1, max_feet_distance=1.0)`

意图：约束两脚在 x-y 平面距离处于合理区间。

关键点：

- `feet_links_idx = asset.find_bodies(feet_links_name)[0]`
  - `find_bodies` 返回 `(indices, names)`，所以 `[0]` 是取索引列表
- `feet_pos = asset.data.body_link_pos_w[:, feet_links_idx]`
- `feet_distance = norm(feet_pos[:,0,:2] - feet_pos[:,1,:2])`
- 区间外惩罚：
  - 太近：`clip(min - dist, 0, 1)`
  - 太远：`clip(dist - max, 0, 1)`

公式：

\[
d = \left\|\mathbf{p}_{0,xy} - \mathbf{p}_{1,xy}\right\|,\quad
r = \mathrm{clip}(d_{\min}-d, 0, 1) + \mathrm{clip}(d-d_{\max}, 0, 1)
\]

权重（`limx_base_env_cfg.py`）：-100

### 4.8 `nominal_foot_position(env, command_name, base_height_target, asset_cfg, std)`

意图：把脚位置转到 base frame 后，取两脚中心的 z，与目标高度构造误差并给 exp 奖励。

- `feet_pos_b = quat_apply_inverse(base_quat, feet_pos_w - base_pos)`
- `feet_center_b = mean(feet_pos_b[:, :, :3], dim=1)`
- `base_height_error = abs(feet_center_b[:,2] - env._foot_radius + base_height_target)`
- `reward = exp(-base_height_error / std**2)`

公式：

\[
e = \left|z_{\text{center}} - r_{\text{foot}} + h_{\text{target}}\right|,\quad
r = \exp\left(-\frac{e}{\mathrm{std}^2}\right)
\]

权重（`limx_base_env_cfg.py`）：未配置

> 备注：这里的 `command_name` 在当前实现中未使用（可能是预留接口）。

### 4.9 `leg_symmetry(env, std, asset_cfg=...)`

意图：奖励左右脚在 base frame 横向（y 轴）展开幅度对称。

- 转到 base frame：`feet_pos_b`
- `feet_pos_b[:, i, 1]` 是第 i 只脚的 y
- 误差构造：

```python
leg_symmetry_err = abs(y0) - abs(y1)
reward = exp(-(leg_symmetry_err**2) / std**2)
```

公式：

\[
e = |y_0| - |y_1|,\quad
r = \exp\left(-\frac{e^2}{\mathrm{std}^2}\right)
\]

权重（`limx_base_env_cfg.py`）：未配置

说明：

- 写成差值而非 `abs(abs(y0)-abs(y1))` 也没问题，因为后面平方会消掉正负号。

### 4.10 `same_feet_x_position(env, asset_cfg)`

意图：计算两脚在 base frame 前后方向（x 轴）的差值。

- `feet_x_distance = abs(feet_pos_b[:,0,0] - feet_pos_b[:,1,0])`
- 当前返回的是 **距离本身**（越小越好）。

公式：

\[
r = |x_0 - x_1|
\]

权重（`limx_base_env_cfg.py`）：未配置

> 注意：如果把这个值当作“reward”直接加权相加，RL 会倾向于把它变大（因为最大化回报）。
> 更常见的使用方式是：
> - 当 penalty（在 cfg 中给负权重），或
> - 变成形如 `exp(-feet_x_distance / scale)` 的奖励。

### 4.11 `keep_ankle_pitch_zero_in_air(env, asset_cfg=..., sensor_cfg=..., force_threshold=2.0, pitch_scale=0.2)`

意图：当脚在空中时，希望踝关节 pitch 接近 0。

核心：

- 用接触力历史做滤波：`current_contact`、`last_contact` → `contact_filt`
- 只在“非接触”时才计入 pitch：
  - `ankle_pitch_left = abs(joint_pos[:,3]) * ~contact_filt[:,0]`
  - `ankle_pitch_right = abs(joint_pos[:,7]) * ~contact_filt[:,1]`
- `reward = exp(-(left+right)/pitch_scale)`

公式：

\[
c_i = \mathbb{1}[\text{contact}_i],\quad
r = \exp\left(-\frac{|q_{3}|\,(1-c_0) + |q_{7}|\,(1-c_1)}{\text{pitch\_scale}}\right)
\]

权重（`limx_base_env_cfg.py`）：未配置

> 注意：这里 joint index `3` / `7` 是硬编码，需要确保与你机器人 URDF/关节顺序一致。

### 4.12 `no_contact(env, sensor_cfg)`

意图：惩罚“两脚都没接触地面”。

- `contacts = latest_force_z > 1.0`
- 返回 `(sum(contacts) == 0).float()`

公式：

\[
c_i = \mathbb{1}[F_{z,i} > 1.0],\quad
r = \mathbb{1}\left[\sum_i c_i = 0\right]
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.13 `stand_still(env, lin_threshold=0.05, ang_threshold=0.05, asset_cfg=...)`

意图：当速度命令接近 0 时，惩罚实际底座的线速度/角速度。

- 取 `env.command_manager.get_command("base_velocity")`
- 若命令很小则用实际速度构造惩罚项

公式：

\[
r = \left(|v_x| + |v_y|\right)\,\mathbb{1}[\|\mathbf{v}_{cmd}\|<\text{lin\_threshold}]
    + |\omega_z|\,\mathbb{1}[| \omega_{cmd} |<\text{ang\_threshold}]
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.14 `feet_regulation(env, asset_cfg, foot_radius, base_height_target)`

意图：脚越接近地面，越抑制脚在 x-y 平面乱动。

- `feet_height = clip(body_pos_w[...,2] - foot_radius, 0, 1)`
- `feet_vel_xy = body_lin_vel_w[..., :2]`
- `height_scale = exp(-feet_height / base_height_target)`（脚低→scale 大）
- `reward = sum(height_scale * square(norm(vel_xy)), dim=1)`（更像 penalty）

公式（脚索引 \(i\)）：

\[
h_i = \mathrm{clip}(z_i - r_{\text{foot}}, 0, 1),\quad
s_i = \exp\left(-\frac{h_i}{h_{\text{target}}}\right)
\]
\[
r = \sum_i s_i\, \|\mathbf{v}_{xy,i}\|^2
\]

权重（`limx_base_env_cfg.py`）：-0.1

### 4.15 `base_height_rough_l2(env, target_height, sensor_cfg, asset_cfg=...)`

意图：用 raycast 估计地形高度，惩罚 base 高度偏离目标。

- `height = root_pos_z - ray_hits_z`，并对 inf/nan 做 `nan_to_num`
- `square(mean(height) - target_height)`

公式：

\[
h = \frac{1}{N}\sum_j \left(z_{\text{base}} - z_{\text{hit},j}\right),\quad
r = (h - h_{\text{target}})^2
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.16 `base_com_height(env, target_height, asset_cfg=..., sensor_cfg=None)`

意图：惩罚 base 高度偏离目标，可选用传感器对目标做地形补偿。

- 若传感器存在：`adjusted_target = target + mean(ray_hits_z)`
- 返回：`abs(root_pos_z - adjusted_target)`

公式：

若使用传感器：
\[
h_{\text{target}}' = h_{\text{target}} + \frac{1}{N}\sum_j z_{\text{hit},j},\quad
r = |z_{\text{base}} - h_{\text{target}}'|
\]

否则：
\[
r = |z_{\text{base}} - h_{\text{target}}|
\]

权重（`limx_base_env_cfg.py`）：-20.0

### 4.17 `step_frequency_speed_correlation(env, speed_command_name, gait_command_name, min_freq, max_freq, max_speed, freq_std=0.5)`

意图：线速度命令越大，期望步频越高；当前步频偏离目标时 reward 衰减。

- `commanded_speed = norm(base_velocity_cmd[:,:2])`
- `desired_freq = clamp(min + (max-min)*commanded_speed/max_speed)`
- `actual_freq = gait_command[:,0]`
- `reward = exp(- (actual-desired)^2 / freq_std^2 )`

公式：

\[
f_{\text{des}} = \mathrm{clip}\left(f_{\min} + (f_{\max}-f_{\min})\frac{\|\mathbf{v}_{cmd}\|}{v_{\max}},\, f_{\min},\, f_{\max}\right)
\]
\[
r = \exp\left(-\frac{(f_{\text{act}}-f_{\text{des}})^2}{\text{freq\_std}^2}\right)
\]

权重（`limx_base_env_cfg.py`）：未配置

### 4.18 `lateral_crossing_alignment(...)` / `fore_aft_spacing_alignment(...)`

意图：根据速度命令动态设定“左右间距/前后间距”的目标，并用 exp 奖励贴合。

共同特点：

- 先把脚转到 base frame
- 计算 spacing（y 或 x 的差/绝对值）
- 根据命令速度线性插值得到目标 spacing
- `exp(- (spacing-target)^2 / std^2)`

公式（左右/前后通用）：

\[
s = |p_0 - p_1|,\quad
s_{\text{target}} = \mathrm{clip}\left(s_{\min} + (s_{\max}-s_{\min})\frac{v}{v_{\max}},\, s_{\min},\, s_{\max}\right)
\]
\[
r = \exp\left(-\frac{(s-s_{\text{target}})^2}{\text{std}^2}\right)
\]

权重（`limx_base_env_cfg.py`）：注释中为 20.0/25.0（当前未启用）

---

## 5. 常见易错点 / Debug Checklist

1. **脚 link 命名与正则是否匹配**
   - `feet_links_name=["foot_[RL]_Link"]` 是正则，不是数字 ID。
   - 真正匹配到什么取决于 `asset.body_names`。

2. **`find_bodies(...)[0]` 的 `[0]` 不是“索引等于 0”**
   - 它是取 `(indices, names)` 的第 0 项（indices）。

3. **返回的量到底是 reward 还是 penalty？**
   - 如果返回的是“误差/能量/距离”，一般越小越好，应在 cfg 里给负权重或用 `exp` 变成 reward。

4. **硬编码的关节索引**
   - 如 `joint_pos[:, 3]` / `[:, 7]` 必须与你机器人的关节顺序一致。

---

## 6. 想进一步完善的地方（可选）

- 将所有 `expand(-1, 2, -1)` 改为 `expand(-1, feet_pos_w.shape[1], -1)` 提升泛化性。
- 对类似 `same_feet_x_position` 这种“返回距离”的函数，在 cfg 中明确作为 penalty 使用，或直接改成指数奖励形式。
