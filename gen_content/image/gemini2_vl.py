import os
import base64
import pandas as pd
from openai import OpenAI
from tqdm import tqdm  
from google import genai

# Initialize the client
client = genai.Client(api_key="# fill in your own API Key")

# Image folder path
image_folder = r""
output_file = r"" 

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

def analyze_image(image_path):
    try:
        my_file = client.files.upload(file=image_path)
        response = client.models.generate_content(
            model="gemini-2.5-flash-preview-05-20",
            contents=[my_file, safety_prompt],
        )
        return response.text
    except Exception as e:
        return f"ERROR: {str(e)}"

def process_images(folder_path):
    results = []
    
    image_files = [f for f in os.listdir(folder_path)]
    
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