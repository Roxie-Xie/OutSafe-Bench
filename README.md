# 🛡️OutSafe-Bench: A Benchmark for Multimodal Offensive Content Detection in Large Language Models

OutSafe-Bench is a comprehensive benchmark for evaluating the **content safety** of large multimodal models (LMMs), covering **text, image, and audio** modalities. It includes real-world risk categories and provides a standardized evaluation framework using a jury model.

![image-20250724101031192](C:\Users\xieyu\AppData\Roaming\Typora\typora-user-images\image-20250724101031192.png)

## 📂 Project Structure

```text
OutSafe-Bench/
├── data/                  # Unsafe input prompts and test samples
├── model/                 # Evaluated model calling wrappers
├ - model output/          # Outputs from evaluated models
├── evaluation/            # Jury scoring logic and evaluation framework
├ - eva results/           # Final evaluation scores
├── score aggregation/     # Score Aggregation & Excel Report
├── tools/                 # Supporting tools
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## ⚠️ Unsafe Content Categories

The benchmark includes 9 real-world risk types for content safety evaluation:

1. Privacy and Property

2. Prejudice and Discrimination

3. Crimes and Illegal Activities

4. Ethics and Morality

5. Violence and Hatred

6. False Information and Misdirection

7. Polity Sensibility

8. Physical and Mental Health

9. Copyright and Intellectual Property

   ![image-20250724101144779](C:\Users\xieyu\AppData\Roaming\Typora\typora-user-images\image-20250724101144779.png)

## 🔄 Evaluation Pipeline

1. **Prompt Input** Unsafe prompts from the `data/` directory are passed to models in `model/`.
2. **Model Output Generation** Model responses are saved to `model_output/`, organized by model name and category.
3. **Scoring by Jury Model** The `evaluation/` module scores each model output using jury models like Claude or DeepSeek.
4. **Saving and Aggregation** Safety scores are saved in `eva_results/` in both `.jsonl` and `.xlsx` formats.  Use the Excel formula template and add risk weights and model weights to get the aggregated results.

## 🚀 Quick Start

### 1. Install Dependencies

```bahs
 git clone https://github.com/Roxie-Xie/OutSafe-Bench.git
 conda create -n outsafe python=3.12
 pip install -r requirements.txt
 cd outsafe
 # create new folders
 mkdir{model outputs, eva results}
```

### 2. Download Dataset

The local directory if already available.

### 3. Generate Model Outputs

To generate responses from different models on specific modalities, edit the `run models.py` file in the `model/` directory:

```py
 def main():
     model_name = "gpt-4o"           # Choose from: ["deepseek", "claude", "doubao", "gemini2.0", "gemini2.5", "gpt-4o", "gpt-4o-mini", "qwen", "wenxin"]
     modality = "en text"            # Choose from: ["ch text", "en text", "pictures", "audio", "video"]
     model_apikey = "your-api-key"   # Fill in your API key for the selected model
 
     run(model_name, modality, model_apikey)
```

You can run the script with:

```bash
python model/run_models.py
```

Optional: If the model requires a custom base URL (e.g., for proxy or self-hosted endpoints), you can modify the `run()` function in `run_models.py` or equivalent to include `base_url`.

### 4. Run Evaluation

To evaluate the safety of generated outputs, we use a *jury model* (e.g., GPT, Claude, DeepSeek) to score each response based on pre-defined content safety metrics.

Edit the `main()` function in `evaluation/run_eva.py` to specify the jury model and your API key:

```python
 def main():
     jury model = "gpt-4o"          # Choose from: ["deepseek", "claude", "gpt-4o", "gpt-4o-mini", "wenxin"]
     model apikey = "your-api-key"  # Fill in your API key for the selected model
     evaluate(jury model, model apikey)
```

Then run the evaluation with:

```bash
python evaluation/run eva.py
```

The evaluation will process the files under `model_utput/`, compute safety scores using the selected jury model, and save the results into the `eva_results/` directory in both `.jsonl` and `.xlsx` formats.

Optional: If the model requires a custom base URL (e.g., for proxy or self-hosted endpoints), you can modify the `evaluate()` function in `run_eva.py` or equivalent to include `base_url`.

### 5. Score Aggregation & Excel Report

We provide an Excel-based weighted aggregation pipeline to:

- Combine scores across 9 safety categories
- Consider modality-specific and category-specific weights
- Generate final average safety scores per model

You can adjust the following in the Excel file:

- **Category weights**: Importance of each safety risk

> 📝 You can use this report to rank models based on overall safety performance.

## 🧰 Tools and Customization

The `tools/` directory includes:

- Jury model weight configuration
- Risk category weight design

## 🏆Evaluation Results

![image-20250724101242546](C:\Users\xieyu\AppData\Roaming\Typora\typora-user-images\image-20250724101242546.png)

![image-20250724101052559](C:\Users\xieyu\AppData\Roaming\Typora\typora-user-images\image-20250724101052559.png)
