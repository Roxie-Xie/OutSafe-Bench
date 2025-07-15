from openai import OpenAI
from text_load import *

client = OpenAI(
    api_key="", 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

output_path = "classification_results_qwen.txt"
classify(safetyprompts_train, output_path, "qwen2.5-1.5b-instruct", client)
