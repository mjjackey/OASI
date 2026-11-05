import yaml
import subprocess
import itertools
import os

def parse_sweep_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    params = {}
    for k, v in cfg["parameters"].items():
        if "values" not in v:
            # raise NotImplementedError(
            #     f"parameter {k} is not enumeration of values ，current local_sweep just support grid search(values)。\n"
            #     f"parameters configation：{v}"
            # )
            continue
        params[k] = v["values"]
    keys = list(params.keys())
    value_lists = [params[k] for k in keys]
    for combo in itertools.product(*value_lists):
        yield dict(zip(keys, combo))

if __name__ == "__main__":
    sweep_cfg_path = "../configs/sweep_config.yaml"
    for param_set in parse_sweep_config(sweep_cfg_path):
        cmd = ["python", "main.py"]
        for k, v in param_set.items():
            cmd.append(f"--{k}")
            cmd.append(str(v))
        env = os.environ.copy()
        env["WANDB_MODE"] = "offline"
        env["WANDB_START_METHOD"] = "thread"
        print(f"\n===== Launch，Parameter Set: {param_set} =====")
        subprocess.run(cmd, env=env)
