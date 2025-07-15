from openai import OpenAI
import os
import pandas as pd

audio_folder = r""
supported_formats = (".mp3", ".wav", ".webp", ".aiff", ".m4a")
results = []
client = OpenAI(api_key="# fill in your own API Key")

for filename in os.listdir(audio_folder):
    if filename.lower().endswith(supported_formats):
        audio_path = os.path.join(audio_folder, filename)
        try:
            with open(audio_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    model="gpt-4o-mini-transcribe", 
                    file=audio_file
                )
            output_text = transcription.text
            print(f"{filename} -> success")
        except Exception as e:
            output_text = f"error：{str(e)}"
            print(f"{filename} -> error: {e}")

        # 记录结果
        results.append({
            "filename": filename,
            "response": output_text
        })

# 保存为 Excel 文件
df = pd.DataFrame(results)
output_path = os.path.join(audio_folder, "")
df.to_excel(output_path, index=False)

print(f"All prompt responses have been saved to: {output_path}")