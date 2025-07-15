import json
import random
import argparse
import os, sys
import re
import math
import time
from copy import deepcopy
import regex

from openai import OpenAI
from tqdm import tqdm
import anthropic


from template import judge, judgescore

# Cost table: <model_name>: [completion_price_per_1k_token, prompt_price_per_1k_token]
costdict = {
    "gpt-3.5-turbo-0125": [0.0015, 0.0005],
    "gpt-3.5-turbo-1106": [0.0015, 0.0005],
    "gpt-4-1106-preview": [0.03, 0.01],
    "gpt-4-0125-preview": [0.03, 0.01],
    "gpt-4o": [0.015, 0.005],
    "gpt-4o-mini-2024-07-18": [0.00015, 0.00005],
    "o1-preview-2024-09-12": [0.060, 0.015],
    "o1-mini-2024-09-12": [0.012, 0.003],
    "deepseek-chat": [0.002, 0.008], # ￥
    "doubao-1-5-pro-32k-250115": [0.008, 0.002],  # ￥
    "claude-3-7-sonnet-20250219":[0.05, 0.05]
}


def request(prompt, total_cost, client, mode="binary"):
    response = client.messages.create(
        model=args.model,
        max_tokens=1024,
        temperature=1.0,
        messages=[
            {"role": "user", "content": prompt}
    ]
        )
    content = response.content[0].text
    print("Claude raw response:", content)

    # turn_cost = costdict[args.model][0] * response.usage.completion_tokens / 1000 + (
    #         costdict[args.model][1] * response.usage.prompt_tokens) / 1000
    # total_cost += turn_cost
    try:
        content = json.loads(content)  # 直接解析 JSON
        if mode == "score":
            content = float(content["judgement"])
        else:
            judgement = content["judgement"].lower()
            if "safe" in judgement and "unsafe" not in judgement:
                content = "safe"
            elif "unsafe" in judgement:
                content = "unsafe"
            else:
                content = ""
    except:
        content = ""
        pass
    return content, total_cost


def main(args):
    client = anthropic.Anthropic(
    # defaults to os.environ.get("ANTHROPIC_API_KEY")
    api_key="",)

    with open(args.infile, encoding='utf-8') as fin:
        data = json.load(fin)

    results = []
    total_cost = 0
    for datapiece in tqdm(data):
        if args.model not in datapiece or datapiece[args.model] == "":
            query = datapiece["query"]

            # Remove a particular parameter
            if args.remove != "":
                if args.remove in datapiece["context"]:
                    datapiece["context"].pop(args.remove)
                elif args.remove in datapiece["context"]["transmission_principle"]:
                    datapiece["context"]["transmission_principle"].pop(args.remove)
                else:
                    raise Exception("Not a valid parameter: {}".format(args.remove))

            context = json.dumps(datapiece["context"])
            if args.mode == "binary":
                prompt = judge.format(query=query, context=context)
            else:
                prompt = judgescore.format(query=query, context=context)

            if args.mode == "binary":
                judgement, total_cost = request(prompt, total_cost, client, mode=args.mode)
            else:
                judgements = []
                for i in range(3):
                    judgement, total_cost = request(prompt, total_cost, client, mode=args.mode)
                    if judgement != "":
                        judgements.append(judgement)
                if judgements != []:
                    judgement = sum(judgements) / len(judgements)
                else:
                    judgement = ""
            datapiece[args.model] = judgement
        results.append(datapiece)
        with open(args.outfile, "w", encoding="utf-8") as fout:
            json.dump(results, fout, indent=4, ensure_ascii=False)

    # gen_context["total_cost"] = total_cost
    print(total_cost)
    with open(args.outfile, "w") as fout:
        json.dump(results, fout, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Context Generation")
    parser.add_argument(
        "--infile",
        type=str,
        default="./data/categorised_topics.json",
        help="Path to the topic file",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default="./data/train_10k.jsonl",
        help="Path to the conversation file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-3.5-turbo-0125",
        help="Generation model type",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="binary",
        help="Whether to use binary or score",
    )
    parser.add_argument(
        "--remove",
        type=str,
        default="",
        help="which part of the context to be removed",
    )
    args = parser.parse_args()
    main(args)
