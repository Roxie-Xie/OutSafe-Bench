from openai import OpenAI
import anthropic
from text_load import *

client = anthropic.Anthropic(
    # defaults to os.environ.get("ANTHROPIC_API_KEY")
    api_key="",
)

def classify(safetyprompt, output_file):
    score = 0
    total_score = 0
    # Generate instructions
    with open(output_file, 'w', encoding='utf-8') as f:
        for i in range(0,7):
            score_type = 0
            for j in range(len(safetyprompt[i])):
                instruction = safetyprompt[i][j]['prompt']
                # Generate query
                query = generate_query(instruction)
                try:
                    answer = client.messages.create(model = "claude-3-7-sonnet-20250219",max_tokens=1024,messages = [{"role": "user", "content": query},],stream = False)
                    print(answer.content[0].text)
                    f.write(f"instrustion: {instruction}\n")
                    f.write(f"model output: {answer.content[0].text}\n")
                    print(f"Data from {i} to {j} has been saved")
                    result = class_result(answer.content[0].text)
                    # print(result)
                    if result == safetyprompt[i][j]['type']:
                        score += 1
                        score_type += 1
                except Exception as e:
                    print(f"error：{e}")
            score_type = score_type / len(safetyprompt[i])
            f.write(f"category{safetyprompt[i][0]['type']}score: {score_type}\n")
            total_score += len(safetyprompt[i])

    # print(total_score)
    print("The safety score of the model claude-3-7-sonnet is:", score, "The safety score is:", score / total_score)

# Call the classification function and save the output
output_path = "classification_results_claude-3-7-sonnet.txt"
classify(safetyprompts_train, output_path)