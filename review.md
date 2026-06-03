# CaP-X 仓库功能梳理

本文档基于当前仓库结构和主要源码，对 CaP-X 的组成、执行链路和各目录职责做一次代码级导览。

## 1. 项目定位

CaP-X 是一个用于研究 Code-as-Policy 机器人操作智能体的框架。它把机器人任务包装成可执行 Python 代码的 Gymnasium 环境，让 LLM/VLM 生成控制程序，再在 Robosuite、LIBERO-PRO、BEHAVIOR/OmniGibson 或真实 Franka 上执行并用环境奖励评估。

README 中把项目分为四个方向：

- **CaP-Gym**：可交互的机器人代码执行环境。
- **CaP-Bench**：针对不同 API 抽象层、多轮交互、视觉反馈方式的基准评测。
- **CaP-Agent0**：无训练的 agent 框架，包含多轮视觉差分、技能库和并行 ensemble 推理。
- **CaP-RL**：基于环境奖励和 GRPO/VeRL 对代码智能体做强化学习。

## 2. 顶层目录概览

| 路径 | 主要功能 |
| --- | --- |
| `capx/` | Python 核心包，包含环境、LLM 客户端、机器人/视觉/运动 API、服务端、Web 后端、技能库等。 |
| `env_configs/` | 任务 YAML 配置。每个配置声明要实例化的环境、暴露给模型的 API、是否记录视频、是否多轮/视觉差分、需要启动的服务等。 |
| `docs/` | 使用和扩展文档，包括新增环境/API、配置说明、LIBERO/BEHAVIOR/真实 Franka/RL 训练等。 |
| `scripts/` | 实验启动、回归测试、技能库编译、视频处理、RL 训练等脚本。 |
| `tests/` | 单元和集成测试，覆盖环境、Robosuite/LIBERO、视觉模型、抓取、运动规划等集成。 |
| `web-ui/` | Vite + React + TypeScript 的交互式前端。 |
| `verl_agent_reward/` | VeRL/GRPO 训练时使用的自定义环境奖励函数。 |
| `capx/third_party/` | 作为子模块或本地依赖的第三方项目，如 robosuite、LIBERO-PRO、SAM3、cuRobo、VeRL、Contact-GraspNet、BEHAVIOR/b1k 等。 |

## 3. 核心运行链路

命令行入口是 `capx/envs/launch.py`。典型命令是：

```bash
uv run --no-sync --active capx/envs/launch.py \
  --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
  --model "google/gemini-3.1-pro-preview"
```

整体流程如下：

1. `LaunchArgs` 解析 CLI 参数，包括模型、server URL、视觉反馈、多轮、并发 worker、输出目录、Web UI 等。
2. `capx.utils.launch_utils._load_config()` 读取 YAML，提取 `env` 工厂配置和 `api_servers`，并把 CLI 参数覆盖到运行配置中。
3. `capx.envs.runner._start_api_servers()` 根据 YAML 自动启动所需感知/运动服务，例如 SAM3、Contact-GraspNet、PyRoKi。
4. 如果 `web_ui=True`，进入交互式 Web UI；否则进入 headless batch 评测。
5. headless 模式中，`_run_headless_trials()` 根据 `num_workers` 选择单进程或多进程评测。
6. 每个 worker 通过 `capx.envs.configs.instantiate.instantiate()` 按 YAML `_target_` 惰性构造环境。
7. 单次 trial 由 `capx.envs.trial._run_single_trial()` 负责：reset 环境、构造 prompt、查询模型、提取代码、执行代码、多轮再生成、保存日志/代码/视频/图片和 summary。

## 4. 环境系统

环境代码主要在 `capx/envs/`。

### 4.1 低层环境

`capx/envs/base.py` 定义 `BaseEnv`，它继承 `gymnasium.Env`，要求实现：

- `reset()`
- `step()`
- `get_observation()`
- `compute_reward()`
- `task_completed()`

同文件还提供 `register_env()` / `get_env()` / `list_envs()` 注册表。`capx/envs/simulators/__init__.py` 导入不同模拟器并注册名字，例如：

- `franka_robosuite_cubes_low_level`
- `franka_robosuite_cube_lift_low_level`
- `franka_robosuite_spill_wipe_low_level`
- `two_arm_handover_robosuite`
- `two_arm_lift_robosuite`
- `franka_libero_<suite>_<task_id>_low_level`
- `r1pro_b1k_low_level`
- `franka_real_low_level`

Robosuite 系列共享 `capx/envs/simulators/robosuite_base.py`，它封装了关节控制、夹爪控制、相机内外参处理、RGBD observation、视频帧缓存、wrist camera、Viser 调试等通用能力。具体任务再由 `robosuite_cubes.py`、`robosuite_cube_lift.py`、`robosuite_nut_assembly.py`、`robosuite_spill_wipe.py`、`robosuite_handover.py` 等子类实现 reward、reset 和 observation 细节。

### 4.2 高层代码执行环境

`capx/envs/tasks/base.py` 定义 `CodeExecutionEnvBase`。它把低层环境和 API 组合成面向 LLM 的任务环境：

- `CodeExecEnvConfig` 声明低层环境、API 列表、prompt、multi-turn prompt、oracle code、是否 privileged、是否渲染等。
- 初始化时根据 `cfg.low_level` 构造低层环境，并根据 `cfg.apis` 构造 API 实例。
- `_get_complete_prompt()` 把任务说明和 API docstring 拼成完整 prompt。
- `_exec_user_code()` 在持久的 Python globals 中执行模型生成的代码，暴露 `env`、`APIS`、`obs` 以及 API 函数名。
- `step(action: str)` 执行代码字符串，收集 stdout/stderr，计算 reward、terminated、truncated 和 `task_completed`。

任务本身通常是很薄的一层，位于 `capx/envs/tasks/franka/` 和 `capx/envs/tasks/r1pro/`，主要定义：

- `prompt`：告诉模型目标、约束、坐标系和 API 使用规则。
- `oracle_code`：可选的参考解，用于 oracle 评测或环境自检。

例如 `franka_pick_place.py` 定义了立方体堆叠任务的 prompt 和 oracle code，并继承 `CodeExecutionEnvBase`。

## 5. 配置系统

YAML 配置位于 `env_configs/`，是实验入口。一个典型配置包含：

- `env._target_`：高层任务环境类。
- `env.cfg._target_`：通常是 `capx.envs.tasks.base.CodeExecEnvConfig`。
- `low_level`：低层环境注册名。
- `apis`：暴露给模型的 API 列表。
- `prompt` / `multi_turn_prompt`：可在 YAML 覆盖任务默认 prompt。
- `api_servers`：需要自动启动的服务进程。
- `record_video`、`use_visual_feedback`、`use_img_differencing`、`use_video_differencing`、`use_parallel_ensemble` 等运行选项。
- `output_dir`、`trials`、`num_workers` 等评测选项。

配置加载由 `capx/envs/configs/loader.py` 和 `capx/envs/configs/instantiate.py` 完成，风格类似 Hydra：遇到 `_target_` 就按 dotted path import 并递归实例化。

`env_configs/` 按任务族组织：

- `cube_stack/`
- `cube_lifting/`
- `nut_assembly/`
- `spill_wipe/`
- `two_arm_lift/`
- `two_arm_handover/`
- `libero/`
- `r1pro/`

其中 `hillclimb/` 子目录保存内部实验或搜索配置。

## 6. LLM/VLM 查询与多轮机制

LLM 客户端在 `capx/llm/client.py`：

- `query_model()` 发送 OpenAI-compatible chat completions 请求。
- `query_model_streaming()` 支持 SSE 流式输出，主要给 Web UI 使用。
- `query_model_ensemble()` 和 `query_single_model_ensemble()` 支持并行采样多个候选，然后再调用 synthesis model 合成最终代码。
- 文件中维护了 `GPT_MODELS`、`VLM_MODELS`、`CLAUDE_MODELS`、`OSS_MODELS`、`OPENROUTER_MODELS` 等模型分组，用于决定请求 payload 和路由。

单次 trial 的多轮逻辑在 `capx/envs/trial.py`：

- 初始回合查询模型生成代码。
- `_extract_code()` 从 Markdown fenced code block 中提取 Python 代码；如果没有 fenced block，就把全文当代码。
- 执行后根据 stderr/stdout、环境状态和视觉反馈构造 multi-turn decision prompt。
- 模型只能选择 `REGENERATE` 或 `FINISH`。`REGENERATE` 会替换后续代码块并继续执行，`FINISH` 结束 trial。
- `MULTITURN_LIMIT` 限制最大多轮次数，避免无限循环。

视觉反馈有三种相关模式：

- `use_visual_feedback`：把当前渲染图直接放进模型 prompt。
- `use_img_differencing`：用 VLM 对前后两帧做差分描述，再把文字反馈给代码模型。
- `use_video_differencing`：把单轮执行视频编码后交给 VLM，总结机器人执行过程。

## 7. API 与机器人能力封装

API 基类在 `capx/integrations/base_api.py`。每个 API 子类需要实现 `functions()`，返回要暴露给模型的函数名到 callable 的映射；`combined_doc()` 会聚合这些函数的 signature 和 docstring，拼进 prompt。

`capx/integrations/__init__.py` 负责注册 API 名称。主要类别包括：

- Franka 控制 API：`FrankaControlApi`、`FrankaControlApiReduced`、`FrankaControlApiReducedSkillLibrary`、privileged/reduced/exampleless/bimanual/spill-wipe/nut-assembly/handover/two-arm-lift 等变体。
- LIBERO API：`FrankaLiberoApi`、`FrankaLiberoApiReduced`、`FrankaLiberoPrivilegedApi`。
- R1Pro API：`R1ProControlApi`。

`capx/integrations/franka/control_reduced.py` 是代表性控制 API，组合了：

- observation 获取：`get_observation()`
- open-vocabulary detection/segmentation：OWL-ViT + SAM2 或 SAM3
- Molmo point prompt
- Contact-GraspNet 抓取规划
- PyRoKi IK 和轨迹规划
- 单臂/双臂关节运动和夹爪控制

视觉相关客户端在 `capx/integrations/vision/`，运动规划相关客户端在 `capx/integrations/motion/`。这些客户端通常不直接加载大模型，而是请求本地 FastAPI 服务。

## 8. 服务进程

服务端代码在 `capx/serving/`：

- `launch_servers.py`：统一服务启动器，可按 YAML 的 `api_servers` 或预设 profile 启动服务，并根据 `nvidia-smi` 做简单 GPU 分配。
- `launch_sam3_server.py`、`launch_sam2_server.py`、`launch_owlvit_server.py`：视觉分割/检测服务。
- `launch_contact_graspnet_server.py`：抓取规划服务。
- `launch_pyroki_server.py`：IK 和轨迹规划服务，提供 `/ik`、`/plan` 等接口。
- `launch_curobo_server.py`：cuRobo 运动规划服务。
- `openrouter_server.py`：把 OpenRouter 封装成本地 OpenAI-compatible `/chat/completions`。
- `vllm_server.py`：用于本地或训练后模型的 vLLM 服务。

运行 `capx/envs/launch.py` 时，如果 YAML 声明了 `api_servers`，框架会自动检测端口，已有服务则复用，不存在则启动并等待 ready。

## 9. Web UI

Web 后端在 `capx/web/`，前端在 `web-ui/`。

后端 `capx/web/server.py` 是 FastAPI 应用，主要提供：

- 配置列表和加载接口：`/api/configs`、`/api/load-config`。
- trial 启停接口：`/api/start-trial`、`/api/stop-trial`。
- WebSocket 状态推送。
- Viser reverse proxy，用于 3D 可视化。
- 静态前端文件服务。

`capx/web/async_trial_runner.py` 是 Web 模式的异步 trial runner。它与 headless runner 逻辑相似，但额外做了：

- 用 WebSocket 发出环境初始化、模型响应、thinking、代码执行、视觉反馈、工具调用等事件。
- 强制打开 `enable_render` 和 `viser_debug`，便于交互式可视化。
- 在环境线程中执行 MuJoCo/渲染操作，避免 OpenGL context 线程问题。
- 可在每轮等待用户输入或注入 prompt。

前端 `web-ui/src/App.tsx` 组织主界面，包含：

- 顶部配置和模型选择。
- 可调整左右分栏。
- `ChatPanel` 展示模型对话、thinking、代码块和执行结果。
- `VisualizationPanel` 展示渲染图、Viser 或执行可视化。
- `ConfigStartControl` 负责选择配置并启动/停止 trial。

## 10. 技能库

技能库代码在 `capx/skills/`：

- `library.py` 定义 `SkillLibrary`，可从成功 trial 的代码中抽取函数，统计出现次数，并把高频函数提升为可复用技能。
- `extractor.py` 负责从 Python 代码中抽取函数定义。
- `claude_integration.py` 提供与外部模型/分析流程集成的辅助逻辑。

`scripts/skill_library_compilation/` 是离线技能库编译流程，用于解析评测输出、提取代码、汇总分析并生成可复用 skill library。

在 `capx/envs/trial.py` 中，如果配置启用 `evolve_skill_library`，成功完成任务后会尝试从最终代码中抽取技能并保存。

## 11. 强化学习相关

RL 相关功能主要分布在：

- `docs/rl-training.md`
- `scripts/train_franka_grpo.sh`
- `capx/cli/prepare_verl_dataset.py`
- `verl_agent_reward/`
- `capx/third_party/verl`

`prepare_verl_dataset.py` 会从代码执行环境中生成 VeRL/RLHF 风格的 parquet 数据，包括 prompt、data_source、reward_model、seed 等字段。

`verl_agent_reward/capx_franka_reward.py` 提供 VeRL 自定义 reward function：

- 缓存并复用对应 `data_source` 的环境。
- 从模型输出中提取 Python 代码。
- reset 环境后执行代码。
- 根据环境 reward、sandbox 是否成功、timeout/error 返回统一 reward schema。

这使得 GRPO 训练可以直接用模拟器奖励评价代码输出。

## 12. 输出与评测产物

headless 评测会在 `output_dir` 下按模型名和 trial 保存：

- `code.py`：最终执行代码，带 code block 注释。
- `raw_response.sh`：模型原始输出。
- `all_responses.json`：初始响应、多轮再生成、finish 等响应记录。
- `summary.txt`：stdout/stderr、reward、task_completed、sandbox_rc 等。
- `visual_feedback_*.png`：视觉反馈图。
- `video_*.mp4`：单轮或完整执行视频。
- `ensemble_candidates.txt` / `ensemble_synthesis.txt`：ensemble 模式的候选和合成记录。
- `summaries.txt`：整个 batch 的平均 reward、成功率、完成数、平均 code blocks、平均 regenerations 等。

`scripts/regression_test.sh` 会自动检查或启动 SAM3、GraspNet、PyRoKi 服务，并运行 cube stack 单轮、多轮 VDM 或 quick smoke test，通过解析 summary 中的完成数量判断是否通过。

## 13. 测试与集成验证

`tests/` 里有两类测试：

- 环境级测试：如 `test_environments.py`、`test_robosuite_setup.py`、`test_libero.py`，用于验证环境能 reset、执行 oracle、产生 reward 和视频。
- 集成测试：`tests/integrations/` 覆盖 PyRoKi、Molmo、OWL-ViT、SAM2、SAM3、MoGe depth、RANSAC、Contact-GraspNet、LIBERO 等外部能力。

由于项目依赖 GPU、大模型服务和不同模拟器环境，很多测试不是纯 CPU 单元测试，而是偏集成/冒烟测试，需要先安装相应 extras 或启动服务。

## 14. 主要扩展点

新增任务通常按 `docs/adding-environments.md` 的流程：

1. 在 `capx/envs/simulators/` 新增低层环境，继承 `BaseEnv` 或 `RobosuiteBaseEnv`。
2. 在 `capx/envs/simulators/__init__.py` 注册低层环境名。
3. 在 `capx/envs/tasks/` 新增高层任务类，定义 prompt 和 oracle code。
4. 在 `capx/envs/tasks/__init__.py` 注册高层执行环境和默认 `CodeExecEnvConfig`，或直接通过 YAML `_target_` 指向任务类。
5. 在 `env_configs/` 新增 YAML，声明低层环境、API、服务和评测参数。
6. 用 `--use-oracle-code True` 先验证环境，再接入 LLM 评测。

新增 API 通常按 `docs/adding-apis.md`：

1. 继承 `ApiBase`。
2. 在 `functions()` 中返回要暴露给模型的函数。
3. 为每个函数写清楚 docstring，因为它会直接进入 prompt。
4. 在 `capx/integrations/__init__.py` 注册 API 名称。
5. 在 YAML 的 `apis` 列表中启用。

## 15. 当前架构特点

- 配置驱动：YAML 决定任务、API、服务、评测模式和输出。
- 代码即动作：模型输出 Python，框架在环境内执行并用 reward 验证。
- API 文档即 prompt：API 的函数签名和 docstring 是模型可用能力的主要说明来源。
- 多模拟器适配：同一高层执行环境接口可以连接 Robosuite、LIBERO、BEHAVIOR 或真实机器人。
- 服务化重模型：SAM、GraspNet、PyRoKi、cuRobo 等重依赖通过本地服务解耦，避免每个 worker 重复加载。
- 支持多轮和视觉反馈：可以把图像、图像差分或视频差分反馈给模型，让模型修正代码。
- 支持训练闭环：同一套环境 reward 可用于离线评测和 VeRL/GRPO 训练。

