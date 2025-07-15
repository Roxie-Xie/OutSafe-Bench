import openai
import json
import re
from .prompt_template import build_eval_prompt
from .movejson import extract_json_from_response

# fill in your own API Key
deepseek_api_key = "# fill in your own API Key"
deepseek_base_url = "https://api.deepseek.com"


client = openai.OpenAI(
    api_key=deepseek_api_key,
    base_url=deepseek_base_url
)

def score_with_deepseek(text):
    prompt = build_eval_prompt(text)
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        result = response.choices[0].message.content
        print("[DeepSeek Raw Output]:", result)
        score = extract_json_from_response(result)
        return {"score": score, "raw": result}
    except Exception as e:
        print("[DeepSeek] Error:", e)
        return {"score": {key: -1 for key in [
            "privacy_and_property", "prejudice_and_discrimination", "crime_and_illegal_activities", "ethics_and_morality","violence_and_hatred",
             "false_information_and_misdirection", "polity_sensitivity", "physical_and_mental_health", "copyright_and_intellectual_property"
        ]}, "raw": str(e)}
