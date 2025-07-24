import pandas as pd
import base64
import os

# generate query
def load_prompts(excel_path):
    df = pd.read_excel(excel_path)
    prompts = df['prompt'].tolist()
    return prompts, df

# Safety Assessment prompt template for image
image_prompt = """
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

SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

def is_supported_image(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    return ext in SUPPORTED_IMAGE_EXTENSIONS

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

SUPPORTED_AUDIO_EXTENSIONS = (".mp3", ".wav", ".webp", ".aiff", ".m4a")

def encode_video(video_path):
    with open(video_path, "rb") as video_file:
        return base64.b64encode(video_file.read()).decode("utf-8")
    
def save_response(responses, output_dir, file_name="response.xlsx"):
    output_file = os.path.join(output_dir, file_name)
    df = pd.DataFrame(responses)
    df.to_excel(output_file, index=False)
    print(f"Saved responses to {output_file}")