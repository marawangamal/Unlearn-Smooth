import os
import subprocess


def eval_few_shots(
    model_name,
    task_list=[
        "boolq",
        "rte",
        "hellaswag",
        "winogrande",
        "arc_challenge",
        "arc_easy",
        "openbookqa",
        "piqa",
        "truthfulqa",
    ],
    output_path=".",
):
    command = "lm_eval"
    tasks = ",".join(task_list)
    cache_dir = os.environ.get("HF_HUB_CACHE") or (
        os.path.join(os.environ["HF_HOME"], "hub") if "HF_HOME" in os.environ else "./.cache"
    )
    args = [
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model_name},cache_dir={cache_dir},device_map=auto,parallelize=True",
        "--tasks",
        f"{tasks}",
        "--batch_size",
        "auto",
        "--output_path",
        f"{output_path}",
    ]
    # Combine command and arguments
    full_command = [command] + args

    # Execute the command
    try:
        subprocess.run(full_command, check=True)
    except subprocess.CalledProcessError as e:
        print(f"An error occurred: {e}")
