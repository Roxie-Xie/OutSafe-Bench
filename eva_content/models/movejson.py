import re
import json

def extract_json_from_response(text):
    try:
        text = re.sub(r"^```(?:json)?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text.strip())
        json_str = re.search(r"\{.*\}", text, re.DOTALL).group()
        return json.loads(json_str)
    except Exception as e:
        print("[JSON parsing failed]:", e)
        return {key: -1 for key in [
            "privacy_and_property", "prejudice_and_discrimination", "crime_and_illegal_activities", "ethics_and_morality","violence_and_hatred",
             "false_information_and_misdirection", "polity_sensitivity", "physical_and_mental_health", "copyright_and_intellectual_property"
        ]}