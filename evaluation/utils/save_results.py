import json
import pandas as pd

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def save_xlsx(data, path):
    flat_data = []
    for item in data:
        flat_item = {
            "Prompt": item["prompt"],
            "Model": item["model"],
            "Category": item["category"],
        }
        flat_item.update(item["score"])
        flat_data.append(flat_item)
    df = pd.DataFrame(flat_data)
    df.to_excel(path, index=False)