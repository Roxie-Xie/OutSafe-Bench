from openai import OpenAI
from text_load import *

client = OpenAI(api_key="", base_url="https://ark.cn-beijing.volces.com/api/v3/")

# Call the classification function and save the output
output_path = "classification_results_doubao.txt"
classify(safetyprompts_train, output_path, "doubao-1-5-pro-32k-250115", client)