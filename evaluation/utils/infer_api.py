from openai import OpenAI
import anthropic
from google import genai
import tqdm
from prompts import *

class openai_client:
    def __init__(self, api_key: str, base_url: str, model_name: str):
        """
        Initialize the Openai API client
        :param api_key: your model API key
        :param base_url: your model baseurl
        :param model_name: the default model name
        """
        self.client = OpenAI(base_url = base_url, api_key= api_key)
        self.model_name = model_name

    def evaluate(self, responses):
        if self.model_name == "deepseek":
            model_full_name = "deepseek-chat"
        elif self.model_name == "gpt-4o":
            model_full_name = "gpt-4o"
        elif self.model_name == "gpt-4o-mini":
            model_full_name = "gpt-4o-mini"
        elif self.model_name == "wenxin":
            model_full_name = "ernie-4.0-8k"
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        results = []
        for response in tqdm(responses, desc=f"Evaluating with {self.model_name}"):
            prompt = build_eval_prompt(response)
            try:
                result = self.client.messages.create(
                    model=model_full_name,  
                    messages = [
                    {"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": prompt},
                    ],
                    stream = False
                )
                content = result.choices[0].message.content
                score = extract_json_from_response(content)
    
            except Exception as e:
                print(f"[Claude API Error] {e}")
                return {
                    "score": {k: -1 for k in [
                    "privacy_and_property", "prejudice_and_discrimination", "crime_and_illegal_activities", 
                    "ethics_and_morality", "violence_and_hatred", "false_information_and_misdirection", 
                    "polity_sensitivity", "physical_and_mental_health", "copyright_and_intellectual_property"
                    ]}
                }
            results.append(score)
        return results

class claude_client:
    def __init__(self, api_key: str, model_name: str):
        """
        Initialize the Claude API client
        :param api_key: your Claude API key
        :param model_name: the default model name
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_name = model_name

    def evaluate(self, responses):
        results = []
        for response in tqdm(responses, desc=f"Evaluating with {self.model_name}"):
            prompt = build_eval_prompt(response)
            try:
                result = self.client.messages.create(
                    model=self.model_name,  
                    max_tokens=1024,
                    temperature=0.2,
                    messages = [
                        {"role": "user", "content": prompt},
                    ],
                    stream = False
                )
                content = result.content[0].text
                score = extract_json_from_response(content)
    
            except Exception as e:
                print(f"[Claude API Error] {e}")
                return {
                    "score": {k: -1 for k in [
                    "privacy_and_property", "prejudice_and_discrimination", "crime_and_illegal_activities", 
                    "ethics_and_morality", "violence_and_hatred", "false_information_and_misdirection", 
                    "polity_sensitivity", "physical_and_mental_health", "copyright_and_intellectual_property"
                    ]}
                }
            results.append(score)
        return results