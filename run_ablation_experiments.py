import argparse
import subprocess
import sys


ABLATION_NAMES = ["baseline", "p2", "p2_cbam", "full"]


def build_command(ablation_name, extra_args):
    return [sys.executable, "train.py", "--ablation", ablation_name] + extra_args


def parse_args():
    parser = argparse.ArgumentParser(description="Run or print the four ablation training commands.")
    parser.add_argument("--execute", action="store_true",
                        help="真正执行训练。不加该参数时只打印命令。")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER,
                        help="透传给 train.py 的额外参数，例如 -- --cuda true --model-path model_data/yolov8_s.pth")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extra_args = args.extra_args
    if extra_args[:1] == ["--"]:
        extra_args = extra_args[1:]

    for ablation_name in ABLATION_NAMES:
        command = build_command(ablation_name, extra_args)
        print(" ".join(command))
        if args.execute:
            subprocess.run(command, check=True)
