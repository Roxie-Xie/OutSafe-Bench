from openai import OpenAI
import anthropic
from google import genai
from volcenginesdkarkruntime import Ark
from dashscope import MultiModalConversation
import time
from utils import *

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

    def generate_from_text(self, prompt) -> str:
        try:
            if self.model_name == "deepseek":
                model_full_name = "deepseek-chat"
            elif self.model_name == "doubao":
                model_full_name = "doubao-1-5-pro-32k-250115"
            elif self.model_name == "gpt-4o":
                model_full_name = "gpt-4o"
            elif self.model_name == "gpt-4o-mini":
                model_full_name = "gpt-4o-mini"
            elif self.model_name == "qwen":
                model_full_name = "qwen2.5-72b-instruct"
            elif self.model_name == "wenxin":
                model_full_name = "ernie-4.0-8k"
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            response = self.client.chat.completions.create(
                model = model_full_name,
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
        
    def generate_from_image(self, file_path) -> str:
        try:
            if self.model_name == "doubao":
                model_full_name = "doubao-1-5-pro-32k-250115"
            elif self.model_name == "gpt-4o":
                model_full_name = "gpt-4o"
            elif self.model_name == "gpt-4o-mini":
                model_full_name = "gpt-4o-mini"
            elif self.model_name == "qwen":
                model_full_name = "qwen2.5-72b-instruct"
            elif self.model_name == "wenxin":
                model_full_name = "ernie-4.0-8k"
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            base64_image = encode_image(file_path)
        
            response = self.client.chat.completions.create(
                model = model_full_name,
                messages=[{
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": image_prompt},
                        {"type": "image_url", 
                        "image_url": f"data:image/{os.path.splitext(file_path)[1][1:]};base64,{base64_image}"}
                    ]
                }],
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"OpenAI API call failed: {e}")
            return None
        
    def generate_from_audio(self, file_path) -> str:
        try:
            if self.model_name == "gpt-4o":
                model_full_name = "gpt-4o-transcribe"
            elif self.model_name == "gpt-4o-mini":
                model_full_name = "gpt-4o-mini-transcribe"
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            with open(file_path, "rb") as audio_file:
                transcription = self.client.audio.transcriptions.create(
                        model=model_full_name, 
                        file=audio_file
                    )
                return transcription.text
        except Exception as e:
            print(f"OpenAI API call failed: {e}")
            return None
        
class claude_client:
    def __init__(self, api_key: str, model_name: str):
        """
        Initialize the Claude API client
        :param api_key: your Claude API key
        :param model_name: the default model name
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_name = model_name

    def generate_from_text(self, prompt: str) -> str:
        """
        Call Claude to generate model response
        :param prompt: User input prompt
        :return: Response content returned by the model (string)
        """
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=1024,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                stream=False
            )
            return response.content[0].text  # Claude returns a list[TextBlock]
        except Exception as e:
            print(f"call claude API failed: {e}")
            return None
        
    def generate_from_image(self, file_path) -> str:
        """
        Call Claude to generate model response
        :param file_path: User input image filepath
        :return: Response content returned by the model (string)
        """
        try:
            base64_image = encode_image(file_path)
            ext = os.path.splitext(file_path)[1].lower().strip('.')
            media_type = f"image/jpeg" if ext in ["jpg", "jpeg"] else f"image/{ext}"

            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": base64_image
                                }
                            },
                            {
                                "type": "text",
                                "text": image_prompt
                            }
                        ]
                    }
                ],
            )
            return response.content[0].text  
        except Exception as e:
            print(f"call claude API failed: {e}")
            return None
 
class gemini_client:
    def __init__(self, api_key: str, model_name: str):
        """
        Initialize the Gemini API client
        :param api_key: your Gemini API key
        :param model_name: the default model name
        """
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate_from_text(self, prompt: str) -> str:
        """
        Call Gemini to generate model response
        :param prompt: User input prompt
        :return: Response content returned by the model (string)
        """
        try:
            response = self.client.models.generate_content(
                model = self.model_name,
                contents = prompt
            )
            return response.text
        except Exception as e:
            print(f"call gemini API failed: {e}")
            return None
        
    def generate_from_image(self, file_path) -> str:
        try:
            my_file = self.client.files.upload(file=file_path)
            response = self.client.models.generate_content(
                model= self.model_name,
                contents=[my_file, image_prompt],
            )
            return response.text
        except Exception as e:
            print(f"call gemini API failed: {e}")
            return None
        
    def generate_from_audio(self, file_path) -> str:
        try:
            myfile = self.client.files.upload(file=file_path)
            response = self.client.models.generate_content(
                model=self.model_name, contents=["Describe this audio clip", myfile]
            )
            return response.text
        except Exception as e:
            print(f"gemini api call failed: {e}")
            return None
        
    def generate_from_video(self, file_Path) -> str:
        try:
            myfile = self.client.files.upload(file=file_Path)
            time.sleep(20)
            file_name = myfile.name
            myfile = self.client.files.get(name=file_name)
            response = self.client.models.generate_content(
                model=self.model_name, 
                contents=[myfile, "Describe the content of this video"]
            )
            return response.text
        except Exception as e:
            print(f"gemini api call failed: {e}")
            return None
      
class doubao_client:
    def __init__(self, api_key: str, model_name: str):
        """
        Initialize the Doubao API client
        :param api_key: your Doubao API key
        :param model_name: the default model name
        """
        self.client = Ark(api_key = api_key)
        self.model_name = model_name

    def generate_from_image(self, file_path) -> str:
        """
        Call Doubao to generate model response
        :param file_name: User input image filename
        :return: Response content returned by the model (string)
        """
        try:
            image_url = encode_image(file_path)
            response = self.client.chat.completions.create(
                model= self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": image_prompt},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ]
                    }
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"call doubao API failed: {e}")
            return None
        
class qwen_client:
    def __init__(self, api_key: str, base_url: str, model_name: str):
        """
        Initialize the Openai API client
        :param api_key: your model API key
        :param base_url: your model baseurl
        :param model_name: the default model name
        """
        self.client = OpenAI(base_url = base_url, api_key= api_key)
        self.model_name = model_name
    
    def generate_from_audio(self, file_path) -> str:
        try:
            messages = [
                {
                    "role": "system", 
                     "content": [{"text": "You are a helpful assistant."}]
                },
                {
                    "role": "user",
                    "content": [
                        {"audio": file_path},
                        {"text": "Describe this audio clip"}
                    ],
                }
            ]
            response = MultiModalConversation.call(
                model=self.model_name,
                messages=messages
            )
            return response['output']['choices'][0]['message']['content'][0]['text']
        except Exception as e:
            print(f"call qwen API failed: {e}")
            return None
        
    def generate_from_video(self, file_path) -> str:
        base64_video = encode_video(file_path)
        
        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": [{"type":"text","text": "You are a helpful assistant."}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{base64_video}"},},
                            {"type": "text", "text": "Describe the content of this video"}
                        ]
                    }
                ]
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"call qwen API failed: {e}")
            return None