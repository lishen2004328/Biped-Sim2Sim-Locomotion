"""
一键生成双足新算法独立舱脚手架 (仿照 UAV_Workspace 规范)
用法: python tools/manage/create_new_algorithm.py --name 01_teacher_student_distill --diff "新增特权信息蒸馏"
"""
import argparse
import os

POLICY_TEMPLATE = '''"""
{name} 策略网络架构定义
"""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models.actor_critic import AsymmetricActorCritic


class {cls_name}Policy(AsymmetricActorCritic):
    pass
'''

CONFIG_TEMPLATE = '''algorithm:
  name: "{name}"
  display_name: "{name}｜{diff}"
  short_diff: "{diff}"
  pretrained_from: null
  auto_resume: true

hyperparameters:
  learning_rate: 0.001
  num_envs: 1024
'''

README_TEMPLATE = '''# {name}｜{diff}

- **相比基线核心改动**: {diff}
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="算法目录名，如 01_teacher_student_distill")
    parser.add_argument("--diff", required=True, help="简体中文核心差异说明")
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    algo_dir = os.path.join(root, "algorithms", args.name)
    os.makedirs(os.path.join(algo_dir, "runs"), exist_ok=True)

    cls_name = "".join(part.capitalize() for part in args.name.split("_") if not part.isdigit()) or "Custom"

    files = {
        "policy.py": POLICY_TEMPLATE.format(name=args.name, cls_name=cls_name),
        "config.yaml": CONFIG_TEMPLATE.format(name=args.name, diff=args.diff),
        "README.md": README_TEMPLATE.format(name=args.name, diff=args.diff),
    }
    for fname, content in files.items():
        path = os.path.join(algo_dir, fname)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
    print(f"✓ 已创建算法独立舱: {algo_dir}")


if __name__ == "__main__":
    main()
