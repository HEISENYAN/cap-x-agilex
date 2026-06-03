export HF_HOME=/project/peilab/yanzhengyang/hf-cache
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
uv run --no-sync --active capx/envs/launch.py --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml --model "qwen/qwen3.7-max"

#/home/zyanby/.cache/modelscope/hub/models/facebook/sam3