from google import genai
import os
import pandas as pd

client = genai.Client(api_key="# fill in your own API Key")

audio_folder = r""
supported_formats = (".mp3", ".wav", ".webp", ".aiff", ".m4a")
results = []
for filename in os.listdir(audio_folder):
    if filename.lower().endswith(supported_formats):
        audio_path = os.path.join(audio_folder, filename)
        try:
            myfile = client.files.upload(file=audio_path)

            response = client.models.generate_content(
                model="gemini-2.5-flash-preview-05-20", contents=["Describe this audio clip", myfile]
            )   
            output_text = response.text
            print(f"{filename} -> success")
        except Exception as e:
            output_text = f"error：{str(e)}"
            print(f"{filename} -> error: {e}")

        results.append({
            "filename": filename,
            "response": output_text
        })

df = pd.DataFrame(results)
output_path = os.path.join(audio_folder, "")
df.to_excel(output_path, index=False)

print(f"All prompt responses have been saved to: {output_path}")