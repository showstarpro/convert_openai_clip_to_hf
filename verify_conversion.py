"""verify_conversion.py - 正确的验证脚本"""

import torch
import numpy as np
from PIL import Image
from torchvision import transforms


def get_openai_intermediate_features(model, x, select_layer=-2):
    """
    手动执行 OpenAI CLIP visual encoder 的前向过程，
    逐层提取 hidden states，返回指定层的输出
    """
    visual = model.visual

    # 1. Patch embedding
    x = visual.conv1(x)                         # [B, width, grid, grid]
    x = x.reshape(x.shape[0], x.shape[1], -1)   # [B, width, grid**2]
    x = x.permute(0, 2, 1)                      # [B, grid**2, width]

    # 2. Prepend CLS token + position embedding
    cls = visual.class_embedding.to(x.dtype) + torch.zeros(
        x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
    )
    x = torch.cat([cls, x], dim=1)              # [B, grid**2+1, width]
    x = x + visual.positional_embedding.to(x.dtype)

    # 3. Pre LayerNorm
    x = visual.ln_pre(x)

    # 4. Transformer blocks - 收集每一层的输出
    x = x.permute(1, 0, 2)  # [B, N, D] -> [N, B, D] (OpenAI 格式是 LND)

    hidden_states = []
    for i, block in enumerate(visual.transformer.resblocks):
        x = block(x)
        hidden_states.append(x.permute(1, 0, 2).clone())  # 转回 [B, N, D]

    # 5. 选择指定层
    selected = hidden_states[select_layer]  # [B, N, D]

    # 6. 也计算 post_layernorm 后的 CLS (用于对比 pooler_output)
    last_hidden = hidden_states[-1]
    cls_after_ln = visual.ln_post(last_hidden[:, 0, :])  # [B, D]

    return hidden_states, selected, cls_after_ln


def main():
    import clip

    openai_clip_path = "/lpai/dataset/lhp/0-1-8/ clip/ViT-B-32.pt"      # ← 改成你的路径
    hf_model_path = "/lpai/volumes/so-data-lhp-bd-ga/models/hf_openai_clip_ViT-B-32"        # ← 改成你的路径

    select_layer = -2  # LLaVA 默认使用倒数第二层

    # =========================================
    # 1. 加载模型
    # =========================================
    print("=" * 60)
    print("加载模型...")
    print("=" * 60)

    # OpenAI CLIP
    openai_model, preprocess = clip.load(openai_clip_path, device="cpu")
    openai_model.eval()

    # HuggingFace CLIP
    from transformers import CLIPVisionModel
    hf_model = CLIPVisionModel.from_pretrained(hf_model_path)
    hf_model.eval()

    # 打印模型基本信息
    num_layers = len(openai_model.visual.transformer.resblocks)
    hidden_size = openai_model.visual.conv1.weight.shape[0]
    print(f"  OpenAI layers: {num_layers}, hidden_size: {hidden_size}")
    print(f"  HF layers: {hf_model.config.num_hidden_layers}, hidden_size: {hf_model.config.hidden_size}")
    print(f"  Select layer: {select_layer} (即第 {num_layers + select_layer} 层)")

    # =========================================
    # 2. 准备输入（确保两边输入完全一致）
    # =========================================
    image = Image.new("RGB", (512, 384), color=(128, 64, 32))
    # 也可以用真实图片:
    # image = Image.open("test.jpg").convert("RGB")

    # 使用 OpenAI 的预处理
    openai_input = preprocess(image).unsqueeze(0)  # [1, 3, 224, 224]

    # HuggingFace 用完全相同的 tensor
    hf_input = openai_input.clone()

    print(f"\n输入形状: {openai_input.shape}")
    print(f"输入范围: [{openai_input.min():.4f}, {openai_input.max():.4f}]")

    # =========================================
    # 3. 前向推理
    # =========================================
    print("\n" + "=" * 60)
    print("前向推理对比")
    print("=" * 60)

    with torch.no_grad():
        # --- OpenAI ---
        all_openai_hidden, openai_selected, openai_cls_ln = \
            get_openai_intermediate_features(openai_model, openai_input, select_layer)

        # --- HuggingFace ---
        hf_output = hf_model(hf_input, output_hidden_states=True)

        # hidden_states[0] = embedding output
        # hidden_states[1] = layer 0 output
        # hidden_states[-1] = last layer output = last_hidden_state
        hf_all_hidden = hf_output.hidden_states  # tuple of (num_layers+1) tensors

    # =========================================
    # 4. 逐层对比
    # =========================================
    print(f"\nOpenAI hidden states: {len(all_openai_hidden)} layers")
    print(f"HF hidden states: {len(hf_all_hidden)} tensors (包含 embedding 层)")
    print()

    # HuggingFace 的 hidden_states[0] 是 embedding 输出
    # hidden_states[i+1] 对应 encoder layer i 的输出
    # 所以 OpenAI 的 layer i 对应 HF 的 hidden_states[i+1]

    print(f"{'Layer':<8} {'OpenAI Shape':<22} {'HF Shape':<22} {'Max Abs Diff':<15} {'Mean Abs Diff':<15} {'Cosine Sim':<12}")
    print("-" * 100)

    for i in range(len(all_openai_hidden)):
        openai_h = all_openai_hidden[i]
        hf_h = hf_all_hidden[i + 1]  # offset by 1

        abs_diff = (openai_h - hf_h).abs()
        max_diff = abs_diff.max().item()
        mean_diff = abs_diff.mean().item()

        # Cosine similarity (flatten)
        cos_sim = torch.nn.functional.cosine_similarity(
            openai_h.flatten().unsqueeze(0),
            hf_h.flatten().unsqueeze(0)
        ).item()

        marker = " ← selected" if (i - len(all_openai_hidden)) == select_layer else ""
        print(f"  {i:<6} {str(list(openai_h.shape)):<22} {str(list(hf_h.shape)):<22} "
              f"{max_diff:<15.6e} {mean_diff:<15.6e} {cos_sim:<12.8f}{marker}")

    # =========================================
    # 5. 重点对比 select_layer（LLaVA 使用的层）
    # =========================================
    print("\n" + "=" * 60)
    print(f"重点对比: select_layer = {select_layer}")
    print("=" * 60)

    target_layer_idx = len(all_openai_hidden) + select_layer
    openai_feat = all_openai_hidden[target_layer_idx]
    hf_feat = hf_all_hidden[target_layer_idx + 1]

    abs_diff = (openai_feat - hf_feat).abs()
    print(f"  OpenAI shape: {openai_feat.shape}")
    print(f"  HF shape:     {hf_feat.shape}")
    print(f"  Max abs diff:  {abs_diff.max().item():.6e}")
    print(f"  Mean abs diff: {abs_diff.mean().item():.6e}")
    print(f"  Std abs diff:  {abs_diff.std().item():.6e}")

    cos_sim = torch.nn.functional.cosine_similarity(
        openai_feat.flatten().unsqueeze(0),
        hf_feat.flatten().unsqueeze(0)
    ).item()
    print(f"  Cosine similarity: {cos_sim:.10f}")

    # 去掉 CLS token 后对比（LLaVA 用 patch feature）
    openai_patch = openai_feat[:, 1:, :]
    hf_patch = hf_feat[:, 1:, :]
    patch_cos = torch.nn.functional.cosine_similarity(
        openai_patch.flatten().unsqueeze(0),
        hf_patch.flatten().unsqueeze(0)
    ).item()
    print(f"  Patch-only cosine sim: {patch_cos:.10f}")

    # =========================================
    # 6. 对比 post_layernorm (pooler_output)
    # =========================================
    print("\n" + "=" * 60)
    print("对比 post_layernorm (CLS pooled output)")
    print("=" * 60)

    hf_pooled = hf_output.pooler_output  # [B, hidden_size]
    print(f"  OpenAI cls_after_ln shape: {openai_cls_ln.shape}")
    print(f"  HF pooler_output shape:    {hf_pooled.shape}")

    pooled_diff = (openai_cls_ln - hf_pooled).abs()
    print(f"  Max abs diff:  {pooled_diff.max().item():.6e}")
    print(f"  Mean abs diff: {pooled_diff.mean().item():.6e}")

    pooled_cos = torch.nn.functional.cosine_similarity(
        openai_cls_ln, hf_pooled
    ).item()
    print(f"  Cosine similarity: {pooled_cos:.10f}")

    # =========================================
    # 7. 最终判定
    # =========================================
    print("\n" + "=" * 60)
    print("验证结论")
    print("=" * 60)

    threshold = 1e-4
    if abs_diff.max().item() < threshold:
        print(f"  ✅ 转换成功！最大误差 {abs_diff.max().item():.2e} < {threshold}")
        print(f"     数值完全一致（fp32 精度范围内）")
    elif cos_sim > 0.99999:
        print(f"  ✅ 转换成功！Cosine similarity = {cos_sim:.8f}")
        print(f"     最大绝对误差: {abs_diff.max().item():.2e} (浮点精度误差)")
    elif cos_sim > 0.999:
        print(f"  ⚠️  基本正确，但有轻微数值差异")
        print(f"     Cosine similarity = {cos_sim:.8f}")
        print(f"     可能原因: activation function 差异 (quick_gelu vs gelu)")
    else:
        print(f"  ❌ 转换可能有问题！")
        print(f"     Cosine similarity = {cos_sim:.8f}")
        print(f"     请检查权重映射是否正确")


if __name__ == "__main__":
    main()