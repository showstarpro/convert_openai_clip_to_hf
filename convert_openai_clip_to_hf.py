"""
convert_openai_clip_to_hf.py
将 OpenAI CLIP 的 ViT 权重转换为 HuggingFace CLIPVisionModel 格式
"""

import torch
import json
import os
import argparse
from collections import OrderedDict


def convert_openai_clip_to_hf(openai_state_dict, config=None):
    """
    将 OpenAI CLIP 的 visual encoder state_dict 转换为 HuggingFace CLIPVisionModel 格式
    
    Args:
        openai_state_dict: OpenAI CLIP 的完整 state_dict 或仅 visual 部分
        config: 可选的配置信息
    
    Returns:
        hf_state_dict: HuggingFace 格式的 state_dict
    """
    
    # 判断是否包含 "visual." 前缀（完整模型 vs 仅 visual 部分）
    has_visual_prefix = any(k.startswith("visual.") for k in openai_state_dict.keys())
    prefix = "visual." if has_visual_prefix else ""
    
    hf_state_dict = OrderedDict()
    
    # ============ Embeddings ============
    # conv1 -> patch_embedding
    key = f"{prefix}conv1.weight"
    if key in openai_state_dict:
        hf_state_dict["vision_model.embeddings.patch_embedding.weight"] = \
            openai_state_dict[key]
    
    # class_embedding
    key = f"{prefix}class_embedding"
    if key in openai_state_dict:
        hf_state_dict["vision_model.embeddings.class_embedding"] = \
            openai_state_dict[key]
    
    # positional_embedding -> position_embedding.weight
    key = f"{prefix}positional_embedding"
    if key in openai_state_dict:
        hf_state_dict["vision_model.embeddings.position_embedding.weight"] = \
            openai_state_dict[key]
    
    # ============ Pre LayerNorm ============
    key_w = f"{prefix}ln_pre.weight"
    key_b = f"{prefix}ln_pre.bias"
    if key_w in openai_state_dict:
        hf_state_dict["vision_model.pre_layrnorm.weight"] = openai_state_dict[key_w]
        hf_state_dict["vision_model.pre_layrnorm.bias"] = openai_state_dict[key_b]
    
    # ============ Transformer Blocks ============
    # 找出所有 resblock 的层数
    block_indices = set()
    for k in openai_state_dict.keys():
        if "resblocks" in k:
            # 提取层索引
            parts = k.split(".")
            for i, part in enumerate(parts):
                if part == "resblocks":
                    block_indices.add(int(parts[i + 1]))
                    break
    
    for i in sorted(block_indices):
        src_prefix = f"{prefix}transformer.resblocks.{i}"
        dst_prefix = f"vision_model.encoder.layers.{i}"
        
        # --- Layer Norm 1 ---
        hf_state_dict[f"{dst_prefix}.layer_norm1.weight"] = \
            openai_state_dict[f"{src_prefix}.ln_1.weight"]
        hf_state_dict[f"{dst_prefix}.layer_norm1.bias"] = \
            openai_state_dict[f"{src_prefix}.ln_1.bias"]
        
        # --- Self Attention ---
        # OpenAI 使用合并的 in_proj_weight [3*hidden_size, hidden_size]
        # 需要拆分为 q_proj, k_proj, v_proj
        in_proj_weight = openai_state_dict[f"{src_prefix}.attn.in_proj_weight"]
        in_proj_bias = openai_state_dict[f"{src_prefix}.attn.in_proj_bias"]
        
        hidden_size = in_proj_weight.shape[1]
        
        # 拆分 QKV
        q_w, k_w, v_w = in_proj_weight.chunk(3, dim=0)
        q_b, k_b, v_b = in_proj_bias.chunk(3, dim=0)
        
        hf_state_dict[f"{dst_prefix}.self_attn.q_proj.weight"] = q_w
        hf_state_dict[f"{dst_prefix}.self_attn.q_proj.bias"] = q_b
        hf_state_dict[f"{dst_prefix}.self_attn.k_proj.weight"] = k_w
        hf_state_dict[f"{dst_prefix}.self_attn.k_proj.bias"] = k_b
        hf_state_dict[f"{dst_prefix}.self_attn.v_proj.weight"] = v_w
        hf_state_dict[f"{dst_prefix}.self_attn.v_proj.bias"] = v_b
        
        # out_proj
        hf_state_dict[f"{dst_prefix}.self_attn.out_proj.weight"] = \
            openai_state_dict[f"{src_prefix}.attn.out_proj.weight"]
        hf_state_dict[f"{dst_prefix}.self_attn.out_proj.bias"] = \
            openai_state_dict[f"{src_prefix}.attn.out_proj.bias"]
        
        # --- Layer Norm 2 ---
        hf_state_dict[f"{dst_prefix}.layer_norm2.weight"] = \
            openai_state_dict[f"{src_prefix}.ln_2.weight"]
        hf_state_dict[f"{dst_prefix}.layer_norm2.bias"] = \
            openai_state_dict[f"{src_prefix}.ln_2.bias"]
        
        # --- MLP ---
        # c_fc -> fc1, c_proj -> fc2
        hf_state_dict[f"{dst_prefix}.mlp.fc1.weight"] = \
            openai_state_dict[f"{src_prefix}.mlp.c_fc.weight"]
        hf_state_dict[f"{dst_prefix}.mlp.fc1.bias"] = \
            openai_state_dict[f"{src_prefix}.mlp.c_fc.bias"]
        hf_state_dict[f"{dst_prefix}.mlp.fc2.weight"] = \
            openai_state_dict[f"{src_prefix}.mlp.c_proj.weight"]
        hf_state_dict[f"{dst_prefix}.mlp.fc2.bias"] = \
            openai_state_dict[f"{src_prefix}.mlp.c_proj.bias"]
    
    # ============ Post LayerNorm ============
    key_w = f"{prefix}ln_post.weight"
    key_b = f"{prefix}ln_post.bias"
    if key_w in openai_state_dict:
        hf_state_dict["vision_model.post_layernorm.weight"] = openai_state_dict[key_w]
        hf_state_dict["vision_model.post_layernorm.bias"] = openai_state_dict[key_b]
    
    return hf_state_dict


def infer_clip_config(openai_state_dict):
    """
    从 OpenAI CLIP state_dict 推断模型配置
    """
    has_visual_prefix = any(k.startswith("visual.") for k in openai_state_dict.keys())
    prefix = "visual." if has_visual_prefix else ""
    
    # 从 conv1 推断 patch_size 和 num_channels
    conv1_weight = openai_state_dict[f"{prefix}conv1.weight"]
    num_channels = conv1_weight.shape[1]
    patch_size = conv1_weight.shape[2]
    hidden_size = conv1_weight.shape[0]
    
    # 从 positional_embedding 推断 image_size
    pos_embed = openai_state_dict[f"{prefix}positional_embedding"]
    num_positions = pos_embed.shape[0]  # = (image_size/patch_size)^2 + 1
    num_patches = num_positions - 1
    image_size = int((num_patches ** 0.5) * patch_size)
    
    # 从 resblocks 推断层数
    num_layers = 0
    for k in openai_state_dict.keys():
        if "resblocks" in k:
            parts = k.split(".")
            for i, part in enumerate(parts):
                if part == "resblocks":
                    layer_idx = int(parts[i + 1])
                    num_layers = max(num_layers, layer_idx + 1)
                    break
    
    # 从 in_proj_weight 推断 num_attention_heads
    in_proj_w = openai_state_dict[f"{prefix}transformer.resblocks.0.attn.in_proj_weight"]
    # hidden_size 通常是 64 * num_heads
    num_attention_heads = hidden_size // 64
    
    # 从 MLP 推断 intermediate_size
    mlp_fc_weight = openai_state_dict[f"{prefix}transformer.resblocks.0.mlp.c_fc.weight"]
    intermediate_size = mlp_fc_weight.shape[0]
    
    config = {
        "architectures": ["CLIPVisionModel"],
        "model_type": "clip_vision_model",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "image_size": image_size,
        "patch_size": patch_size,
        "num_channels": num_channels,
        "hidden_act": "quick_gelu",  # OpenAI CLIP 默认使用 quick_gelu
        "layer_norm_eps": 1e-5,
        "attention_dropout": 0.0,
        "projection_dim": hidden_size,  # 可根据需要调整
        "torch_dtype": "float32"
    }
    
    return config


def save_hf_model(hf_state_dict, config, output_dir):
    """
    保存为 HuggingFace 格式
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存权重
    torch.save(hf_state_dict, os.path.join(output_dir, "pytorch_model.bin"))
    
    # 保存 config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"模型已保存到 {output_dir}")
    print(f"  - pytorch_model.bin")
    print(f"  - config.json")


def save_hf_model_with_transformers(hf_state_dict, config_dict, output_dir):
    """
    使用 transformers 库保存（推荐，会自动处理所有格式细节）
    """
    from transformers import CLIPVisionModel, CLIPVisionConfig
    
    clip_config = CLIPVisionConfig(**config_dict)
    model = CLIPVisionModel(clip_config)
    
    # 加载转换后的权重
    missing_keys, unexpected_keys = model.load_state_dict(hf_state_dict, strict=False)
    
    if missing_keys:
        print(f"⚠️  Missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"⚠️  Unexpected keys: {unexpected_keys}")
    
    model.save_pretrained(output_dir)
    print(f"✅ HuggingFace CLIPVisionModel 已保存到 {output_dir}")
    
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Convert OpenAI CLIP weights to HuggingFace format"
    )
    parser.add_argument(
        "--openai_clip_path",
        type=str,
        required=True,
        help="OpenAI CLIP 权重路径 (.pt 文件)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出 HuggingFace 模型的目录"
    )
    parser.add_argument(
        "--use_transformers",
        action="store_true",
        default=True,
        help="使用 transformers 库保存（推荐）"
    )
    args = parser.parse_args()
    
    # 加载 OpenAI CLIP 权重
    print(f"加载 OpenAI CLIP 权重: {args.openai_clip_path}")
    
    checkpoint = torch.load(args.openai_clip_path, map_location="cpu")
    
    # 处理不同的 checkpoint 格式
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            openai_state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            openai_state_dict = checkpoint["model"]
        else:
            openai_state_dict = checkpoint
    else:
        # 可能是直接的模型对象（OpenAI CLIP 原始格式）
        openai_state_dict = checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else checkpoint
    
    # 推断配置
    print("推断模型配置...")
    config = infer_clip_config(openai_state_dict)
    print(f"  hidden_size: {config['hidden_size']}")
    print(f"  num_layers: {config['num_hidden_layers']}")
    print(f"  num_heads: {config['num_attention_heads']}")
    print(f"  image_size: {config['image_size']}")
    print(f"  patch_size: {config['patch_size']}")
    print(f"  intermediate_size: {config['intermediate_size']}")
    
    # 转换权重
    print("转换权重...")
    hf_state_dict = convert_openai_clip_to_hf(openai_state_dict)
    
    print(f"转换完成，共 {len(hf_state_dict)} 个参数")
    
    # 保存
    if args.use_transformers:
        save_hf_model_with_transformers(hf_state_dict, config, args.output_dir)
    else:
        save_hf_model(hf_state_dict, config, args.output_dir)


if __name__ == "__main__":
    main()