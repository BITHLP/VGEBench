import os
import base64
import re
import time
import random
import io
from PIL import Image
from pathlib import Path
from openai import OpenAI

# Configuration
KEY_FILE = Path(__file__).parent / "model_api_key.txt"
MODEL_NAME = "gpt-5-mini" 
MAX_RETRIES = 3
RETRY_DELAY_BASE = 2
MODEL_CONFIG = {
    "gpt-5-mini": {"provider": "openAI", "base_url": None},
    "deepseek-v4-flash": {"provider": "deepseek", "base_url": "https://api.deepseek.com"},
    "deepseek-v4-pro": {"provider": "deepseek", "base_url": "https://api.deepseek.com"},
}

def set_model_name(model_name):
    """Set the API model selected by the benchmark parser."""
    global MODEL_NAME
    MODEL_NAME = {"gpt_5_mini": "gpt-5-mini"}.get(str(model_name), str(model_name))

def read_key_file(key_file):
    if not os.path.exists(key_file):
        raise FileNotFoundError(f"Key file not found: {key_file}")
    
    # 尝试不同的编码读取
    encodings = ['utf-8', 'gbk', 'utf-16']
    content = ""
    
    for enc in encodings:
        try:
            with open(key_file, 'r', encoding=enc) as f:
                content = f.read()
            break
        except UnicodeDecodeError:
            continue
    
    if not content:
        raise ValueError(f"无法读取密钥文件 {key_file}")

    return content

def get_api_key(key_file, provider):
    content = read_key_file(key_file)
    provider_lower = provider.lower()

    for line in content.splitlines():
        clean = line.strip()
        if not clean:
            continue
        parts = re.split(r'[：:]', clean, maxsplit=1)
        if len(parts) > 1 and parts[0].strip().lower() == provider_lower:
            return parts[1].strip()

    raise ValueError(f"未在文件中找到 provider '{provider}' 对应的 key")

def get_model_provider(model):
    if model in MODEL_CONFIG:
        return MODEL_CONFIG[model]["provider"]
    if model.lower().startswith("deepseek"):
        return "deepseek"
    return "openAI"

def get_model_base_url(model):
    if model in MODEL_CONFIG:
        return MODEL_CONFIG[model]["base_url"]
    if get_model_provider(model) == "deepseek":
        return "https://api.deepseek.com"
    return None

def create_client(model, key_file):
    provider = get_model_provider(model)
    api_key = get_api_key(key_file, provider)
    base_url = get_model_base_url(model)
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url, timeout=120)
    return OpenAI(api_key=api_key, timeout=120)

def encode_image(image_path, compression=80, blur=0, occlusion=0):
    with Image.open(image_path) as img:
        width, height = img.size
        max_dim = max(width, height)
        if max_dim > 768:
            scale = 768 / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Apply Gaussian Blur if sigma > 0
        if blur > 0:
            from PIL import ImageFilter
            # PIL uses radius for GaussianBlur, which is roughly sigma.
            img = img.filter(ImageFilter.GaussianBlur(radius=blur))

        # Apply Coarse Dropout Occlusion
        if occlusion > 0:
            from PIL import ImageDraw
            draw = ImageDraw.Draw(img)
            img_w, img_h = img.size
            total_pixels = img_w * img_h
            
            # Use deterministic seed within the function if needed, 
            # but ideally randomness is controlled by global seed if this function is called in loop.
            # However, for reproducible random erasing, we need to rely on the `random` module 
            # which we assume is seeded by the caller if needed.
            
            # Strategy: Coarse Dropout
            # Holes: 8 (fixed or random 5-10, user requested fixed 8 or random, but recipe says 8 or 5-10. Let's start with 8 for reproducibility)
            num_holes = 8 
            
            # Calculate hole size
            # Area of one hole = (Total Area * Occlusion Ratio) / Num Holes
            # Side length L = sqrt(Area)
            total_occlusion_area = total_pixels * occlusion
            single_hole_area = total_occlusion_area / num_holes
            hole_side = int(single_hole_area ** 0.5)
            
            if hole_side > 0:
                for _ in range(num_holes):
                    # Random top-left corner
                    # Ensure the whole square is within bounds? 
                    # Standard CoarseDropout usually allows partial crop or ensures it fits.
                    # We'll ensure it fits to guarantee the exact occlusion ratio as much as possible,
                    # or at least simple random placement. 
                    # Let's verify "Random Erasing" paper: usually random location within image.
                    # To be safe and simple: random x in [0, W - L], y in [0, H - L]
                    
                    max_x = max(0, img_w - hole_side)
                    max_y = max(0, img_h - hole_side)
                    
                    x = random.randint(0, max_x)
                    y = random.randint(0, max_y)
                    
                    draw.rectangle([x, y, x + hole_side, y + hole_side], fill=(0, 0, 0))

        # JPEG 不支持透明通道，若为 RGBA 则转为 RGB
        if img.mode == 'RGBA':
            img = img.convert('RGB')

        buffered = io.BytesIO()
        # 使用 JPEG 编码，质量设置为 80 在质量和体积之间平衡较好
        img.save(buffered, format="JPEG", quality=compression)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

def call_openai_with_retry(client, messages, model):
    """
    Calls OpenAI API with retry logic.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages
            )
            
            # Print token usage
            if hasattr(response, 'usage') and response.usage:
                usage = response.usage
                
                def _get_details_str(details):
                    if not details: return ""
                    try:
                        # 兼容 Pydantic model 和 dict
                        d = details if isinstance(details, dict) else (
                            details.model_dump() if hasattr(details, 'model_dump') else (
                                details.dict() if hasattr(details, 'dict') else (
                                    details.__dict__ if hasattr(details, '__dict__') else {}
                                )
                            )
                        )
                        return "(" + ", ".join(f"{k}: {v}" for k, v in d.items()) + ")" if d else ""
                    except:
                        return ""

                input_details = _get_details_str(getattr(usage, 'prompt_tokens_details', None))
                output_details = _get_details_str(getattr(usage, 'completion_tokens_details', None))
                
                print(f"    [Token Usage] Input: {usage.prompt_tokens} {input_details}, Output: {usage.completion_tokens} {output_details}, Total: {usage.total_tokens}")
            
            content = response.choices[0].message.content
            return content.strip() if content else ""
        except Exception as e:
            print(f"    [Attempt {attempt+1}/{MAX_RETRIES}] API Error: {e}")
            if attempt < MAX_RETRIES - 1:
                sleep_time = RETRY_DELAY_BASE * (2 ** attempt) + random.uniform(0, 1)
                print(f"    [Wait] 等待 {sleep_time:.2f} 秒后重试...")
                time.sleep(sleep_time)
            else:
                raise e

def generate_response(system_prompt, user_prompt, image_path, **kwargs):
    """
    Generates a response using OpenAI API.
    user_prompt can be a string (single turn) or a list of dicts (multi-turn history).
    kwargs allow passing compression parameters like compression, blur, occlusion.
    """
    try:
        client = create_client(MODEL_NAME, KEY_FILE)
    except Exception as e:
        return f"Error initializing API client: {e}"

    # system_prompt += "\n You should reason internally but keep the reasoning minimal. Focus on producing the final answer only. Avoid unnecessary internal deliberation."

    final_messages = [
        {"role": "system", "content": system_prompt}
    ]

    # Handle user_prompt being list (history) or string
    if isinstance(user_prompt, list):
        # Copy history
        history = user_prompt.copy()
        
        # If we have an image, we need to attach it to the last user message
        if image_path and os.path.exists(image_path) and history:
            last_msg = history[-1]
            if last_msg.get('role') == 'user':
                existing = last_msg.get('content')
                # 统一为多模态列表结构
                if isinstance(existing, list):
                    # We need to deep copy the list to avoid modifying the original list in user_prompt
                    # if user_prompt was reusing objects. Although history is a shallow copy of the list,
                    # the elements are dicts. history[-1] gets replaced, so that reference is broken.
                    # But 'existing' is a reference to the list inside the dict.
                    # Let's just create a new list for user_content.
                    user_content = list(existing)
                elif isinstance(existing, str):
                    user_content = [{"type": "text", "text": existing}]
                else:
                    user_content = [{"type": "text", "text": str(existing)}]

                try:
                    base64_image = encode_image(image_path, **kwargs)
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    })
                    # Update the last message
                    history[-1] = {"role": "user", "content": user_content}
                except Exception as e:
                    print(f"Error encoding image {image_path}: {e}")
        
        final_messages.extend(history)
        
    else:
        # Single string prompt
        user_content = []
        user_content.append({"type": "text", "text": user_prompt})

        if image_path and os.path.exists(image_path):
            try:
                base64_image = encode_image(image_path, **kwargs)
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                })
            except Exception as e:
                print(f"Error encoding image {image_path}: {e}")
        
        final_messages.append({"role": "user", "content": user_content})

    try:
        response = call_openai_with_retry(client, final_messages, MODEL_NAME)
        return response
    except Exception as e:
        return f"Error calling OpenAI API: {e}"
