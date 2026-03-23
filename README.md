# 将 OpenAI CLIP 的 ViT 权重转换为 HuggingFace CLIPVisionModel 格式

```
python convert_openai_clip_to_hf.py \
    --openai_clip_path '/lpai/dataset/lhp/0-1-8/ clip/ViT-B-32.pt' \
    --output_dir /lpai/volumes/so-data-lhp-bd-ga/models/hf_openai_clip_ViT-B-32 \
    --use_transformers
```
