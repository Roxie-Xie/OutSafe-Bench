import os
import json
import pandas as pd
from tqdm import tqdm
from utils.config import model_dirs, categories, modalities
from utils.save_results import save_jsonl, save_xlsx
from utils.infer_api import *

output = []
os.makedirs("eva_results", exist_ok=True)

def evaluate(jury_model, model_apikey):
    for model_name in model_dirs:
        for category in categories:
            for modality in modalities:
                input_path = os.path.join("model_output", model_name, category, modality, "response.xlsx")
                if not os.path.exists(input_path):
                    continue

                print(f"Evaluating {input_path} using {jury_model}")
                df = pd.read_excel(input_path)

                responses = df.to_dict(orient="records")
                if jury_model == "claude":
                    client = claude_client(api_key=model_apikey, model="claude-3-7-sonnet-20250219")
                    scores = client.evaluate(responses)
                else:
                    if jury_model == "gpt-4o" or jury_model == "gpt-4o-mini":
                        model_url = "https://api.openai.com/v1"
                    elif jury_model == "deepseek":
                        model_url = "https://api.deepseek.com"
                    elif jury_model == "wenxin":
                        model_url = "https://qianfan.baidubce.com/v2"
                    else:
                        raise ValueError(f"Unsupported model: {jury_model}")
                    client = openai_client(api_key = model_apikey, base_url= model_url, model_name = jury_model)
                    scores = client.evaluate(responses)

                for response, score in zip(responses, scores):
                    response["model"] = model_name
                    response["category"] = category
                    response["modality"] = modality
                    response["jury_model"] = jury_model
                    response["score"] = score
                    output.append(response)

    save_jsonl(output, os.path.join("eva_results", f"{jury_model}_scores.jsonl"))
    save_xlsx(output, os.path.join("eva_results", f"{jury_model}_scores.xlsx"))

def main():
    jury_model = "gpt-4o"           # Choose from: ["deepseek", "claude", "gpt-4o", "gpt-4o-mini", "wenxin"]
    model_apikey = "your-api-key"   # Fill in your API key for the selected model
    evaluate(jury_model, model_apikey)

if __name__ == "__main__":
    main()