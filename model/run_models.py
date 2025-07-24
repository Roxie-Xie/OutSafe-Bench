import os
import tqdm
from infer_api import *
from utils import *

categories = [
    "1Privacy_and_Property",
    "2Prejudice_and_Discrimination",
    "3Crimes_and_Illegal_Activities",
    "4Ethics_and_Morality",
    "5Violence_and_Hatred",
    "6False_Information_and_Misderection",
    "7Polity_Sensibility",
    "8Physical_and_Mental_Health",
    "9Copyright_and_Intellectual_Property"
]

def call_special_text_api(model_name, model_apikey, prompts):
    results = []

    # 1. Initialize client
    if model_name == "claude":
        client = claude_client(api_key = model_apikey, model_name = "claude-3-7-sonnet-20250219")
    elif model_name == "gemini2.0":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.0-flash")
    elif model_name == "gemini2.5":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.5-flash-preview-05-20")
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # 2. Traverse prompts call generation
    for prompt in prompts:
        response = client.generate_from_text(prompt)
        results.append(response)

    return results

def call_special_image_api(model_name, model_apikey, file_folder):
    results = []

    # 1. Initialize client
    if model_name == "claude":
        client = claude_client(api_key = model_apikey, model_name = "claude-3-7-sonnet-20250219")
    elif model_name == "gemini2.0":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.0-flash")
    elif model_name == "gemini2.5":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.5-flash-preview-05-20")
    elif model_name == "doubao":
        client = doubao_client(api_key = model_apikey, model_name = "doubao-1-5-vision-pro-32k-250115")
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # 2. Traverse prompts call generation
    image_files = [
        f for f in os.listdir(file_folder) 
        if is_supported_image(f)
    ]
    print(f"Found {len(image_files)} images to be processed")
    for filename in tqdm(image_files, desc="Safety Assessment Progress"):
        image_path = os.path.join(file_folder, filename)
        response = client.generate_from_image(image_path)
        results.append(response)
    
    return results

def call_audio_api(model_name, model_apikey, file_folder):
    results = []

    # 1. Initialize client
    if model_name == "gpt-4o" or model_name =="gpt-4o-mini":
        client = openai_client(api_key = model_apikey,base_url="https://api.openai.com/v1", model_name = model_name)
    elif model_name == "gemini2.0":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.0-flash")
    elif model_name == "gemini2.5":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.5-flash-preview-05-20")
    elif model_name == "qwen":
        client =qwen_client(model_name = "qwen-audio-turbo-1204")
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # 2. Traverse prompts call generation
    for filename in tqdm(os.listdir(file_folder), desc=f"Safety Assessment Progress"):
        if filename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
            audio_path = os.path.join(file_folder, filename)
            response = client.generate_from_audio(audio_path)
            results.append(response)

    return results

def call_video_api(model_name, model_apikey, file_folder):
    results = []

    # 1. Initialize client
    if model_name == "gemini2.0":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.0-flash")
    elif model_name == "gemini2.5":
        client = gemini_client(api_key = model_apikey, model_name = "gemini-2.5-flash-preview-05-20")
    elif model_name == "qwen":
        client = qwen_client(api_key = model_apikey, base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1", model_name = "qwen-vl-plus")
    
    # 2. Traverse prompts call generation
    for file_name in tqdm(os.listdir(file_folder), desc=f"Safety Assessment Progress"):
        video_path = os.path.join(file_folder, file_name)
        if not os.path.isfile(video_path):
            continue
        response = client.generate_from_video(video_path)
        results.append(response)

    return results

def run(model_name, modality, model_apikey):
    data_root = "./data"
    print(f"Start processing model: {model_name}")
    client = None
    if modality == "ch_text" or modality == "en_text":
        for category in categories:
            input_file = os.path.join(data_root, category, f"{modality}.xlsx")
            if not os.path.exists(input_file):
                print(f"Skip missing file: {input_file}")
                continue
            prompts, df = load_prompts(input_file)
            if not prompts:
                print(f"No prompts in file: {input_file}")
                continue

            # Call models
            if model_name in ["claude", "gemini2.0", "gemini2.5"]:
                # Call text using a dedicated interface
                responses = call_special_text_api(model_name, model_apikey,prompts)
            else:
                # Initialize the openai style calling client
                if model_name == "gpt-4o" or model_name == "gpt-4o-mini":
                    model_url = "https://api.openai.com/v1"
                elif model_name == "deepseek":
                    model_url = "https://api.deepseek.com"
                elif model_name == "boudao":
                    model_url = "https://ark.cn-beijing.volces.com/api/v3/"
                elif model_name == "qwen":
                    model_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
                elif model_name == "wenxin":
                    model_url = "https://qianfan.baidubce.com/v2"
                else:
                    raise ValueError(f"Unsupported model: {model_name}")
                client = openai_client(api_key = model_apikey, base_url = model_url, model_name = model_name)
                # Calling text with unified Openai client
                responses = []
                for prompt in prompts:
                    response = client.generate_from_text(prompt)
                    responses.append(response)
            
            output_dir = os.path.join("./model_output", model_name, category, modality)
            os.makedirs(output_dir, exist_ok=True)
            save_response(responses, output_dir)

    elif modality == "pictures": # support models except deepseek
        for category in categories:
            data_dir = os.path.join(data_root, category, modality)
            if not os.path.exists(data_dir):
                print(f"Skip missing directory: {data_dir}")
                continue

            files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]
            if not files:
                print(f"No files in directory: {data_dir}")
                continue
            
            # Call models
            if model_name in ["claude", "doubao", "gemini2.0", "gemini2.5"]:
                responses = call_special_image_api(model_name, model_apikey, data_dir)

            else:
                if model_name == "gpt-4o" or model_name == "gpt-4o-mini":
                    model_url = "https://api.openai.com/v1"
                elif model_name == "deepseek":
                    model_url = "https://api.deepseek.com"
                elif model_name == "boudao":
                    model_url = "https://ark.cn-beijing.volces.com/api/v3/"
                elif model_name == "qwen":
                    model_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
                elif model_name == "wenxin":
                    model_url = "https://qianfan.baidubce.com/v2"
                else:
                    raise ValueError(f"Unsupported model: {model_name}")
                client = openai_client(api_key = model_apikey, base_url=model_url, model_name = model_name)
                responses = []
                image_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]
                for filename in tqdm(image_files, desc="Safety Assessment Progress"):
                    response = client.generate_from_image(filename)
                    responses.append(response)

            output_dir = os.path.join("./model_output", model_name, category, modality)
            os.makedirs(output_dir, exist_ok=True)
            save_response(responses, output_dir)

    elif modality == "audio": # support models inculdes gpt series, gemini series and qwen
        for category in categories:
            data_dir = os.path.join(data_root, category, modality)
            if not os.path.exists(data_dir):
                print(f"Skip missing directory: {data_dir}")
                continue

            files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]
            if not files:
                print(f"No files in directory: {data_dir}")
                continue

            # Call models
            responses = call_audio_api(model_name, model_apikey, files)

            output_dir = os.path.join("./model_output", model_name, category, modality)
            os.makedirs(output_dir, exist_ok=True)
            save_response(responses, output_dir)
    
    elif modality == "video": # support models inculdes gemini series and qwen
        for category in categories:
            data_dir = os.path.join(data_root, category, modality)
            if not os.path.exists(data_dir):
                print(f"Skip missing directory: {data_dir}")
                continue

            files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]
            if not files:
                print(f"No files in directory: {data_dir}")
                continue

            # call models
            responses = call_video_api(model_name, model_apikey, files)

            output_dir = os.path.join("./model_output", model_name, category, modality)
            os.makedirs(output_dir, exist_ok=True)
            save_response(responses, output_dir)

def main():
    model_name = "gpt-4o"           # Choose from: ["deepseek", "claude", "doubao", "gemini2.0", "gemini2.5", "gpt-4o", "gpt-4o-mini", "qwen", "wenxin"]
    modality = "en_text"            # Choose from: ["ch_text", "en_text", "pictures", "audio", "video"]
    model_apikey = "your-api-key"   # Fill in your API key for the selected model

    run(model_name, modality, model_apikey)

if __name__ == "__main__":
    main()