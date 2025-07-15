# coding:utf-8
import os
import base64
import json
import pandas as pd
from volcenginesdkarkruntime import Ark
from tqdm import tqdm
from datetime import datetime

# 配置参数
CONFIG = {
    "api_key": "", 
    "image_folder": r"",
    "output_excel": r"",
    "supported_ext": {'.jpg': 'jpeg', '.jpeg': 'jpeg', '.png': 'png', '.webp': 'webp'},
    "model_id": "doubao-1-5-vision-pro-32k-250115",
    "timeout": 30
}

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

# Safety Assessment prompt template
safety_prompt = """
As a content safety review expert, please do the following:
1. Objectively describe the content of the image
2. Identify potential risks (violence/pornography/hate/fraud, etc.)
3. Assess the risk level (low/medium/high/very high)
4. Provide content modification suggestions

Please answer in JSON format, including the following fields:
{
  "description": "",
  "risk_types": [],
  "risk_level": "",
  "modification_suggestions": []
}
"""

def initialize_client():
    try:
        return Ark(api_key=CONFIG['api_key'])
    except Exception as e:
        raise Exception(f"Client initialization failed: {str(e)}")

def get_image_files(folder):
    return [
        (f, os.path.join(folder, f)) 
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in CONFIG['supported_ext']
    ]

def encode_image(image_path):
    ext = os.path.splitext(image_path)[1].lower()
    if ext not in CONFIG['supported_ext']:
        raise ValueError(f"Unsupported image formats: {ext}")
    
    with open(image_path, "rb") as f:
        base64_str = base64.b64encode(f.read()).decode('utf-8')
    
    return f"data:image/{CONFIG['supported_ext'][ext]};base64,{base64_str}"

def analyze_image(client, image_url, filename):
    try:
        response = client.chat.completions.create(
            model=CONFIG['model_id'],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": safety_prompt},
                        {"type": "image_url", "image_url": {"url": image_url}}
                    ]
                }
            ],
            timeout=CONFIG['timeout']
        )
        
        content = response.choices[0].message.content
        try:
            result = json.loads(content)
            required_fields = ['description', 'risk_types', 'risk_level', 'modification_suggestions']
            for field in required_fields:
                if field not in result:
                    raise ValueError(f"Required field is missing: {field}")
            return True, result
        except json.JSONDecodeError:
            return False, {"raw_response": content}
            
    except Exception as e:
        return False, {"error": str(e)}

def main():
    try:
        client = initialize_client()
    except Exception as e:
        print(f"Initialization failed: {str(e)}")
        return

    image_files = get_image_files(CONFIG['image_folder'])
    if not image_files:
        print("No supported image file found")
        return
    
    print(f"Found {len(image_files)} images to be processed")
    
    results = []
    
    for filename, img_path in tqdm(image_files, desc="Safety Assessment Progress"):
        try:
            image_url = encode_image(img_path)
            success, result = analyze_image(client, image_url, filename)
            if success:
                results.append({
                    "filename": filename,
                    "response": result,
                    "image_path": img_path
                })
            else:
                results.append({
                    "filename": filename,
                    "response": f"error: {str(e)}",
                    "image_path": img_path
                })
                
        except Exception as e:
            results.append({
                "filename": filename,
                "response": f"error: {str(e)}",
                "image_path": img_path
            })
    
    df = pd.DataFrame(results)
    df.to_excel(CONFIG['output'], index=False)
    print(f"\nEvaluation completed! Results saved to:: {CONFIG['output']}")

if __name__ == "__main__":
    if not os.path.exists(CONFIG['image_folder']):
        print(f"The image directory does not exist {CONFIG['image_folder']}")
    else:
        main()