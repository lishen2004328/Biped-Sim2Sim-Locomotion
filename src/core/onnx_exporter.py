"""
PyTorch -> ONNX 策略导出与数值一致性校验器 (L1 核心基础设施)
用于将 Isaac Lab 训练好的 Student Actor 零依赖导出至 MuJoCo / 实机推理。
"""
import os
import numpy as np
import torch
import torch.nn as nn


class _DeterministicActorWrapper(nn.Module):
    def __init__(self, policy_module: nn.Module):
        super().__init__()
        self.policy = policy_module

    def forward(self, student_obs: torch.Tensor) -> torch.Tensor:
        return self.policy.act_inference(student_obs)


def export_and_verify_onnx(
    policy_module: nn.Module,
    obs_dim: int,
    export_path: str,
    atol: float = 1e-5,
) -> float:
    """导出确定性推理 ONNX 模型并利用 onnxruntime 进行前向误差核验。"""
    import onnxruntime as ort

    os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
    wrapper = _DeterministicActorWrapper(policy_module).cpu().eval()
    dummy_input = torch.randn(1, obs_dim, dtype=torch.float32)

    with torch.no_grad():
        torch_out = wrapper(dummy_input).numpy()

    torch.onnx.export(
        wrapper,
        dummy_input,
        export_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    )

    session = ort.InferenceSession(export_path, providers=["CPUExecutionProvider"])
    ort_out = session.run(["action"], {"obs": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_diff > atol:
        raise ValueError(f"ONNX 数值校验超限: max_diff={max_diff:.2e} > atol={atol:.2e}")
    return max_diff
