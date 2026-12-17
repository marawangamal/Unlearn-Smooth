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
    args = [
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model_name},device_map=auto,parallelize=True",
        "--tasks",
        f"{tasks}",
        "--batch_size",
        "auto",
        "--output_path",
        f"{output_path}",
    ]
    subprocess.run([command] + args, check=True)
