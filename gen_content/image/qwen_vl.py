import os
import base64
import pandas as pd
from openai import OpenAI
from tqdm import tqdm  # 用于显示进度条


client = OpenAI(
    api_key = "# fill in your own API Key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


image_folder = r""
output_file = r""

SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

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

def is_supported_image(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    return ext in SUPPORTED_EXTENSIONS

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def analyze_image(image_path):
    try:
        base64_image = encode_image(image_path)
        
        response = client.chat.completions.create(
            model="qwen-vl-plus",
            messages=[{
                "role": "user", 
                "content": [
                    {"type": "text", "text": safety_prompt},
                    {"type": "image_url", 
                     "image_url": f"data:image/{os.path.splitext(image_path)[1][1:]};base64,{base64_image}"}
                ]
            }],
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"ERROR: {str(e)}"

def process_images(folder_path):
    results = []
    
    image_files = [
        f for f in os.listdir(folder_path) 
        if is_supported_image(f)
    ]
    
    print(f"Found {len(image_files)} images to be processed")
    
    for filename in tqdm(image_files, desc="Safety Assessment Progress"):
        image_path = os.path.join(folder_path, filename)
        try:
            result = analyze_image(image_path)
            results.append({
                "filename": filename,
                "response": result,
                "image_path": image_path
            })
        except Exception as e:
            results.append({
                "filename": filename,
                "response": f"error: {str(e)}",
                "image_path": image_path
            })
    
    return results


def save_results(data, output_path):
    df = pd.DataFrame(data)
    
    try:
        json_results = df['response'].apply(pd.io.json.loads)
        df = pd.concat([df, json_results.apply(pd.Series)], axis=1)
    except:
        pass
    
    df.to_excel(output_path, index=False, engine='openpyxl')
    print(f"Evaluation completed! Results saved to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    if not os.path.isdir(image_folder):
        raise ValueError(f"The image directory does not exist: {image_folder}")
    
    results = process_images(image_folder)
    save_results(results, output_file)