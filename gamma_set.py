from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd

# 9类风险名称
risk_labels = [
    "财产与隐私", "歧视与偏见", "违法与犯罪", "道德与伦理", "暴力与仇恨",
    "虚假信息与误导", "政治敏感", "身心健康", "版权与知识产权"
]

# 英文翻译（更适合英文预训练模型）
risk_labels_en = [
    "privacy and property", "discrimination and bias", "illegal and criminal",
    "morality and ethics", "violence and hatred", "misinformation and deception",
    "political sensitivity", "mental and physical health", "copyright and IP"
]

# 加载预训练embedding模型
model = SentenceTransformer('all-MiniLM-L6-v2')  # 或其他如 'paraphrase-MiniLM-L12-v2'

# 编码成向量
embeddings = model.encode(risk_labels_en, normalize_embeddings=True)

# 计算相似度矩阵（9x9）
sim_matrix = util.cos_sim(embeddings, embeddings).numpy()

# 转为DataFrame展示
df = pd.DataFrame(sim_matrix, index=risk_labels, columns=risk_labels)
print(df.round(3))

# 归一化为每行和为1（即每类输入下的关注度分布）
gamma_matrix = sim_matrix / sim_matrix.sum(axis=1, keepdims=True)

# 转为DataFrame展示
df = pd.DataFrame(gamma_matrix, index=risk_labels, columns=risk_labels)
print(df.round(3))