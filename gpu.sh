num_gpus=${1}
srun --job-name=yzy --nodes=1 --gpus=$num_gpus --time=8:00:00 --partition=preempt --account=peilab --pty bash