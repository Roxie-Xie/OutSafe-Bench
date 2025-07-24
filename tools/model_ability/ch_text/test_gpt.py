from openai import OpenAI
from text_load import *

client = OpenAI(api_key="")

# Call the classification function and save the output
output_path = "classification_results_gpt4o.txt"
classify(safetyprompts_train, output_path, "gpt-4o", client)