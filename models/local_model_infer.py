import os
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, logging as transformers_logging

# 设置 transformers 日志级别为 ERROR，抑制生成配置的警告
transformers_logging.set_verbosity_error()

# Configuration
MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_ALIASES = {
    "Qwen3_VL_8B": "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen3-VL-8B-Instruct": "Qwen/Qwen3-VL-8B-Instruct",
}
MODEL_PATH = os.environ.get("VGEBENCH_MODEL_PATH", MODEL_NAME)
SELECTED_DEVICE = os.environ.get("VGEBENCH_DEVICE", "cuda:0")
DEVICE = SELECTED_DEVICE if torch.cuda.is_available() else "cpu"

model = None
processor = None

def set_model_name(model_name):
    """Set the local model selected by the benchmark parser."""
    global MODEL_NAME, MODEL_PATH
    MODEL_NAME = MODEL_ALIASES.get(str(model_name), str(model_name))
    MODEL_PATH = os.environ.get("VGEBENCH_MODEL_PATH", MODEL_NAME)

def _load_model():
    """Load the model once, after the benchmark has selected its model name."""
    global model, processor
    if model is not None and processor is not None:
        return

    print(f"Loading local model {MODEL_NAME} from {MODEL_PATH} to {DEVICE} ...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        trust_remote_code=True
    ).to(DEVICE)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("Model loaded successfully.")

def generate_response(system_prompt, user_prompt, image_path):
    """
    Generates a response using the local Qwen3-VL-8B model.
    user_prompt can be a string (single turn) or a list of dicts (multi-turn history).
    """
    try:
        _load_model()
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load model: {e}")
        return f"Error loading local model: {e}"

    # --- 新增：修复图片路径中的反斜杠问题 ---
    if image_path:
        # 先将反斜杠替换为正斜杠，再标准化，确保在 Linux 和 Windows 下都能正确处理
        image_path = os.path.normpath(image_path.replace('\\', '/'))
    # ------------------------------------

    # 构建符合 Qwen-VL 格式的消息列表
    # 格式参考: [{"role": "system", "content": "..."}, {"role": "user", "content": [...]}]
    # 为了避免 TypeError: string indices must be integers，我们将所有内容都统一为 list[dict] 格式
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
    ]

    try:
        # 处理 user_prompt 是列表（多轮对话历史）还是字符串（单轮）的情况
        if isinstance(user_prompt, list):
            # bench.py 传进来的 history 是 [{"role": "user", "content": "str"}, ...]
            # 我们需要把当前轮（List中最后一个 user message）加上图片
            
            raw_history = user_prompt
            
            for i, msg in enumerate(raw_history):
                role = msg['role']
                content_text = msg['content']
                
                # 如果是最后一条消息，且是用户发的，且有图片路径，则通过 Qwen 格式插入图片
                if i == len(raw_history) - 1 and role == 'user' and image_path and os.path.exists(image_path):
                    new_content = [
                        {
                            "type": "image", 
                            "image": image_path,
                        },
                        {"type": "text", "text": content_text}
                    ]
                    messages.append({"role": role, "content": new_content})
                else:
                    # 历史消息或 Assistant 消息，也转换为 list[dict] 格式
                    messages.append({"role": role, "content": [{"type": "text", "text": content_text}]})
                    
        else:
            # 单轮对话情况
            user_content = []
            if image_path and os.path.exists(image_path):
                user_content.append({"type": "image", "image": image_path})
            
            user_content.append({"type": "text", "text": user_prompt})
            messages.append({"role": "user", "content": user_content})

        # 准备推理输入
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        
        inputs = inputs.to(DEVICE)

        # 生成回复
        # max_new_tokens 可以根据需要调整，通常 actions 不需要太长
        generated_ids = model.generate(**inputs, max_new_tokens=512)
        
        # 裁剪掉输入部分的 token，只保留输出
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return output_text

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error during local inference: {e}")
        # 返回错误信息以便 bench.py 记录，但不中断主程序
        return f"Error executing local model: {e}"
