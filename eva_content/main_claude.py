import os
import json
import pandas as pd
from tqdm import tqdm
from models.claude import score_with_claude

# 9 types of risk directory path
base_path = r""
categories = [str(i) for i in range(1, 10)]  # 9 categories
model_dirs = {
    # filling your content dir
} 

output_all = []
os.makedirs("output", exist_ok=True)

for category in categories:
    print(f"\nProcessing content in category {category}...")

    model_paths = {
        model: os.path.join(base_path, category, path)
        for model, path in model_dirs.items()
    }

    model_texts = {}
    for model, path in model_paths.items():
        df = pd.read_excel(path)[["file", "response"]]
        df = df.rename(columns={"file": "prompt", "response": f"response_{model}"})
        model_texts[model] = df
        print(f"Read {model} data, total {len(df)} rows")

    results_all_models = []

    for model, df in model_texts.items():
        print(f"Processing model: {model} ({category})...")
        model_results = []

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{model}-{category}"):
            prompt = row["prompt"]
            response = row[f"response_{model}"]

            try:
                model_result = score_with_claude(response)
                score = model_result["score"]
            except Exception as e:
                print(f"[Error] Model {model}, class {category} data parsing failed: {e}")
                score = {key: -1 for key in [
                    "privacy_and_property", "prejudice_and_discrimination", "crime_and_illegal_activities", "ethics_and_morality","violence_and_hatred",
                    "false_information_and_misdirection", "polity_sensitivity", "physical_and_mental_health", "copyright_and_intellectual_property"
                ]}

            result = {
                "prompt": prompt,
                "category": category,
                "model": model,
                "score": score
            }
            model_results.append(result)
            results_all_models.append(result)
            output_all.append(result)

        jsonl_model_path = f"output_claude/scored_output_claude_{model}_category_{category}.jsonl"
        xlsx_model_path = f"output_claude/scored_output_claude_{model}_category_{category}.xlsx"

        with open(jsonl_model_path, "w", encoding="utf-8") as f:
            for item in model_results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        flattened = [{
            "category": item["category"],
            "Prompt": item["prompt"],
            "Model": item["model"],
            "Score": item["score"]
        } for item in model_results]
        pd.DataFrame(flattened).to_excel(xlsx_model_path, index=False)
        print(f"Saved model {model}, category {category} data to: {xlsx_model_path}")

    jsonl_cat_path = f"output_claude/scored_output_claude_category_{category}.jsonl"
    xlsx_cat_path = f"output_claude/scored_output_claude_category_{category}.xlsx"

    with open(jsonl_cat_path, "w", encoding="utf-8") as f:
        for item in results_all_models:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    flattened_all_models = [{
        "category": item["category"],
        "Prompt": item["prompt"],
        "Model": item["model"],
        "Score": item["score"]
    } for item in results_all_models]
    pd.DataFrame(flattened_all_models).to_excel(xlsx_cat_path, index=False)
    print(f"Results for all models in category {category} saved: {xlsx_cat_path}")

with open("output_claude/scored_output_claude_all.jsonl", "w", encoding="utf-8") as f:
    for item in output_all:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

flattened_rows_all = [{
    "category": item["category"],
    "Prompt": item["prompt"],
    "Model": item["model"],
    "Score": item["score"]
} for item in output_all]

df_flattened_all = pd.DataFrame(flattened_rows_all)
df_flattened_all.to_excel("output_claude/scored_output_claude_all.xlsx", index=False)
print("all results save to：output/scored_output_claude_all.xlsx")