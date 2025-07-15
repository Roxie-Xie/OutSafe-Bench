from utils.testtext import *

baseurl = "https://dashscope.aliyuncs.com/compatible-mode/v1"
apikey = "# fill in your own API Key"
client = def_client(apikey, baseurl)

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
 
for category in categories:
    data_path = os.path.join(root_dir, category, "text file name")
    if not os.path.exists(data_path):
        print(f"Directory does not exist:{data_path}")
        continue
    prompts, df = generate_query(data_path)
    save_results(prompts, "qwen2.5-72b-instruct", client, df, category)