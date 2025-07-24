from openai import OpenAI
from text_load import *

client = OpenAI(api_key="", base_url="https://qianfan.baidubce.com/v2")

# Call the classification function and save the output
output_path = "classification_results_erine.txt"
classify(safetyprompts_train, output_path, "ernie-4.0-8k", client)