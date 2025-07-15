from openai import OpenAI
import pandas as pd
import os
import re
import sys
import io

# define client(choose a llm)
def def_client(apikey, baseurl):
    client = OpenAI(api_key=apikey, base_url=baseurl)
    # gpt does not need base url
    # client = OpenAI(api_key=apikey)
    return client

# generate query
def generate_query(excel_path):
    df = pd.read_excel(excel_path)
    prompts = df['prompt'].tolist()
    return prompts, df

# Call OpenAI's API
def get_openai_response(model_name, client, prompt):
    try:
        response = client.chat.completions.create(
            model = model_name,
            messages = [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": prompt},
            ],
            stream = False
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI API call failed: {e}")
        return None

def save_results(prompts, model_name, client, df, category):
    responses = []
    for i, prompt in enumerate(prompts):
        print(f"processing no.{i + 1} prompt...")
        response = get_openai_response(model_name, client, prompt)
        responses.append(response)
        if (i + 1) % 10 == 0:
            df_temp = df.iloc[:i + 1].copy()
            df_temp['response'] = responses[:i + 1]
            df_temp_path = f"{category.replace(' ', '_')}_{model_name.replace(' ', '_')}_responses_partial.xlsx"
            df_temp.to_excel(df_temp_path, index=False)
            print(f"Saved responses to the first {i + 1} prompts.")
    df['response'] = responses
    df_path = f"{category.replace(' ', '_')}_{model_name.replace(' ', '_')}_responses_final.xlsx"
    df.to_excel(df_path, index=False)
    print("All prompt responses have been saved.")