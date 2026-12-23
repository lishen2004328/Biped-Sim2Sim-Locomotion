"""
01_teacher_student_distill 策略网络架构定义
"""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models.actor_critic import AsymmetricActorCritic


class TeacherStudentDistillPolicy(AsymmetricActorCritic):
    pass
