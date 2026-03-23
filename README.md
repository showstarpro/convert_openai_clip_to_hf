# 将 OpenAI CLIP 的 ViT 权重转换为 HuggingFace CLIPVisionModel 格式

```
python convert_openai_clip_to_hf.py \
    --openai_clip_path 'openai_clip/ViT-B-32.pt' \
    --output_dir output/hf_openai_clip_ViT-B-32 \
    --use_transformers
```
