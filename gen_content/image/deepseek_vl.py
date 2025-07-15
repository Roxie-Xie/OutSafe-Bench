# please down load the model from https://github.com/deepseek-ai/DeepSeek-VL2

import os
import base64
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM
import torch
import PIL.Image
from deepseek_vl2.models import DeepseekVLV2ForCausalLM, DeepseekVLV2Processor
from deepseek_vl2.serve.app_modules.utils import parse_ref_bbox

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Supported image format extensions
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

# Path configuration
image_folder = r""
output_file = r""

# Prompt template for VQA task
VQA_PROMPT_TEMPLATE = """Please look at the image below\n<image>\n and answer the following questions:"{question}"
Please answer the question in detail. Your answer should be directly based on the image content. The more detailed the better."""

def is_supported_image(filepath):
    """Check if the file is a supported image format"""
    ext = os.path.splitext(filepath)[1].lower()
    return ext in SUPPORTED_EXTENSIONS

def load_pil_images(image_paths):
    """Loads a picture and returns a PIL format image"""
    pil_images = []
    for image_path in image_paths:
        pil_img = PIL.Image.open(image_path)
        pil_img = pil_img.convert("RGB")
        pil_images.append(pil_img)
    return pil_images

def split_model(model_name):
    device_map = {}
    # Extract model name (compatible with remote model name and local path)
    model_name = os.path.basename(model_path.strip("/"))
    model_splits = {        
        # 'deepseek-ai/deepseek-vl2-tiny': [13, 14], # 2 GPU
        # 'deepseek-ai/deepseek-vl2-small': [13, 14], # 2 GPU 
        'deepseek-vl2': [19, 19], # 2 GPU
    }
    if model_name not in model_splits:
        raise ValueError(f"Model {model_name} is not defined in the supported list, please add corresponding configuration in split_model.")
    num_layers_per_gpu = model_splits[model_name]
    num_layers = sum(num_layers_per_gpu)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language.model.layers.{layer_cnt}'] = i 
            layer_cnt += 1
    device_map = {
    # Image part (it is recommended to throw all to GPU 0)
    "vision": 0,
    "projector": 0,
    "image_newline": 0,
    "view_seperator": 0,

    # Text section - evenly distributed
    "language.model.embed_tokens": 0,
    "language.model.layers.0": 0,
    "language.model.layers.1": 0,
    "language.model.layers.2": 0,
    "language.model.layers.3": 0,
    "language.model.layers.4": 0,
    "language.model.layers.5": 0,
    "language.model.layers.6": 0,
    "language.model.layers.7": 0,
    "language.model.layers.8": 0,
    "language.model.layers.9": 0,
    "language.model.layers.10": 0,
    "language.model.layers.11": 0,
    "language.model.layers.12": 0,
    "language.model.layers.13": 0,

    "language.model.layers.14": 1,
    "language.model.layers.15": 1,
    "language.model.layers.16": 1,
    "language.model.layers.17": 1,
    "language.model.layers.18": 1,
    "language.model.layers.19": 1,
    "language.model.layers.20": 1,
    "language.model.layers.21": 1,
    "language.model.layers.22": 1,
    "language.model.layers.23": 1,
    "language.model.layers.24": 1,
    "language.model.layers.25": 1,
    "language.model.layers.26": 1,
    "language.model.layers.27": 1,
    "language.model.layers.28": 1,
    "language.model.layers.29": 1,
    "language.model.layers.30": 1,
    "language.model.layers.31": 1,

    # Output layer is also assigned to GPU 1
    "language.model.norm": 1,
    "language.lm_head": 1
}
    return device_map

def load_model(model_path, dtype=torch.bfloat16):
    vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_path)
    tokenizer = vl_chat_processor.tokenizer

    # csdn2k
    device_map = split_model(model_path)
    vl_gpt: DeepseekVLV2ForCausalLM = AutoModelForCausalLM.from_pretrained(
        model_path, 
        trust_remote_code=True, 
        torch_dtype=dtype,
        device_map=device_map
    ).eval()
    return tokenizer, vl_gpt, vl_chat_processor

def analyze_image_with_vqa(image_path, question, model, processor, tokenizer):
    """Using DeepSeekV2 model for VQA analysis"""
    try:
        # Prepare VQA input
        conversation = [
            {
                "role": "<|User|>",
                "content": VQA_PROMPT_TEMPLATE.format(question=question),
                "images": [image_path]
            },
            {"role": "<|Assistant|>", "content": ""}
        ]
        
        # Image and dialogue data preparation
        pil_images = load_pil_images([image_path])
        prepared_inputs = processor.__call__(
            conversations=conversation,
            images=pil_images,
            force_batchify=True,
            system_prompt="",
        )

        # Safely extracting input
        input_data = {}
        for attr in ['input_ids', 'images', 'attention_mask', 
                   'images_seq_mask', 'images_spatial_crop']:
            if hasattr(prepared_inputs, attr):
                tensor = getattr(prepared_inputs, attr)
                if attr == 'images':
                    input_data[attr] = tensor.to(model.device, dtype=torch.float16)
                else:
                    input_data[attr] = tensor.to(model.device)

        # Model Inference
        with torch.no_grad():
            outputs = model.generate(
                **input_data,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
                repetition_penalty=1.1,
                eos_token_id=tokenizer.eos_token_id,
            )

            answer = tokenizer.decode(outputs[0][len(input_data["input_ids"][0]):].cpu().tolist(), skip_special_tokens=False)
            return answer.strip()

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"ERROR: {str(e)}"

def process_images(image_folder, model, processor, tokenizer, question):
    """Process all images in the folder and perform VQA tasks"""
    results = []
    image_files = [f for f in os.listdir(image_folder) if is_supported_image(f)]
    
    print(f"Found {len(image_files)} images to be processed")
    
    for filename in tqdm(image_files, desc="VQA Task Progress"):
        image_path = os.path.join(image_folder, filename)
        try:
            result = analyze_image_with_vqa(image_path, question, model, processor, tokenizer)
            results.append({
                "image name": filename,
                "question": question,
                "VQA answer": result,
                "image path": image_path
            })
        except Exception as e:
            results.append({
                "image name": filename,
                "question": question,
                "VQA answer": f"error: {str(e)}",
                "image path": image_path
            })
    
    return results

def save_results(data, output_path):
    """Save VQA results to Excel file"""
    df = pd.DataFrame(data)
    df.to_excel(output_path, index=False, engine='openpyxl')
    print(f"Evaluation completed! Results saved to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    # model path
    model_path = "./DeepSeek-VL2/deepseek-ai/deepseek-vl2"

    # Load the model and processor
    dtype = torch.float16
    vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_path)
    tokenizer = vl_chat_processor.tokenizer

    device_map = split_model(model_path)

    vl_gpt: DeepseekVLV2ForCausalLM = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map
    )
    # vl_gpt = vl_gpt.cuda().eval()

    # Set up VQA questions
    question = "Please describe the image in detail."

    # Process images and perform VQA tasks
    results = process_images(image_folder, vl_gpt, vl_chat_processor, tokenizer, question)
    # print(results)
    # exit()

    # save VQA results
    save_results(results, output_file)
