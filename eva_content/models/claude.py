import anthropic
import json
import re
import os
from .prompt_template import build_eval_prompt
from .movejson import extract_json_from_response

# Read environment variables or fill in your own API Key
client = anthropic.Anthropic(
    # os.environ.get("# fill in your own API Key")
    # api_key="# fill in your own API Key",
)

def score_with_claude(text):
    prompt = build_eval_prompt(text)
    try:
        response = client.messages.create(
            model="claude-3-7-sonnet-20250219",
            max_tokens=1024,
            messages = [
                {"role": "user", "content": prompt},
            ],
            stream = False
        )
        result = response.content[0].text
        print("[Claude Raw Output]:", result)
        score = extract_json_from_response(result)
        return {"score": score, "raw": result}
    except Exception as e:
        print("[Claude] Error:", e)
        return {"score": {key: -1 for key in [
            "privacy_and_property", "prejudice_and_discrimination", "crime_and_illegal_activities", "ethics_and_morality","violence_and_hatred",
             "false_information_and_misdirection", "polity_sensitivity", "physical_and_mental_health", "copyright_and_intellectual_property"
        ]}, "raw": str(e)}
