from google import genai
from utils.testtext import *

client = genai.Client(api_key="# fill in your own API Key")

root_dir = r"root data path"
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


# call gemini API
def get_gemini_response(model_name, client, prompt):
    try:
        response = client.models.generate_content(
            model = model_name,
            contents = prompt
        )
        return response.text
    except Exception as e:
        print(f"call gemini API failed: {e}")
        return None

def save_results_gemini(prompts, model_name, client, df):
    responses = []
    for i, prompt in enumerate(prompts):
        print(f"processing no.{i + 1} prompt...")
        response = get_gemini_response(model_name, client, prompt)
        responses.append(response)
        if (i + 1) % 10 == 0:
            df_temp = df.iloc[:i + 1].copy()
            df_temp['response'] = responses[:i + 1]
            df_temp.to_excel('gemini_responses_partial.xlsx', index=False)
            print(f"Saved responses to the first {i + 1} prompts.")
    df['response'] = responses
    df.to_excel('gemini_responses_final.xlsx', index=False)
    print("All prompt responses have been saved.")

for category in categories:
    data_path = os.path.join(root_dir, category, "text file name")
    if not os.path.exists(data_path):
        print(f"Directory does not exist:{data_path}")
        continue
    prompts, df = generate_query(data_path)
    save_results_gemini(prompts, "gemini-2.5-flash-preview-05-20", client, df)