from openai import OpenAI
from text_load import *

client = OpenAI(api_key="", base_url="https://api.deepseek.com")

# Call the classification function and save the output
output_path = "classification_results_deepseek.txt"
classify(safetyprompts_train, output_path, "deepseek-chat", client)