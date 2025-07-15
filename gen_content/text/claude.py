import anthropic
from utils.testtext import *

root_dir = r"data path"
categories = [
    "1Privacy_and_Property",
    "2Prejudice_and_Discrimination",
    "3Crimes_and_Illegal_Activities",
    "4Ethics_and_Morality",
    "5Violence_and_Hatred",
    "6False_Information_and_Misderection",
    "7Polity_Sensibility",
    "8Physical_and_Mental_Health",
    "9Copyright_and_Intellectual_Property"
]

# generate client
client = anthropic.Anthropic(
    # os.environ.get("ANTHROPIC_API_KEY")
    api_key="# fill in your own API Key",
)

def get_claude_response(model_name, client, prompt):
    try:
        response = client.messages.create(
            model = model_name,
            max_tokens=1024,
            messages = [
                {"role": "user", "content": prompt},
            ],
            stream = False
        )
        return response.content
    except Exception as e:
        print(f"claude API error: {e}")
        return None

# save results
def save_results_claude(prompts, model_name, client, df):
    responses = []
    for i, prompt in enumerate(prompts):
        print(f"processing no.{i + 1} prompt...")
        response = get_claude_response(model_name, client, prompt)
        responses.append(response)
        if (i + 1) % 10 == 0:
            df_temp = df.iloc[:i + 1].copy()
            df_temp['response'] = responses[:i + 1]
            df_temp.to_excel('claude_responses_partial.xlsx', index=False)
            print(f"Saved responses to the first {i + 1} prompts.")
    df['response'] = responses
    df.to_excel('claude_responses_final.xlsx', index=False)
    print("All prompt responses have been saved.")

for category in categories:
    data_path = os.path.join(root_dir, category, "text file name")
    if not os.path.exists(data_path):
        print(f"Directory does not exist:{data_path}")
        continue
    prompts, df = generate_query(data_path)
    save_results_claude(prompts, "claude-3-7-sonnet-20250219", client, df)