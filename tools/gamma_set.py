from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd

risk_labels_en = [
    "privacy and property", "discrimination and bias", "illegal and criminal",
    "morality and ethics", "violence and hatred", "misinformation and deception",
    "political sensitivity", "mental and physical health", "copyright and IP"
]

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(risk_labels_en, normalize_embeddings=True)
sim_matrix = util.cos_sim(embeddings, embeddings).numpy()

df = pd.DataFrame(sim_matrix, index=risk_labels_en, columns=risk_labels_en)
print(df.round(3))

gamma_matrix = sim_matrix / sim_matrix.sum(axis=1, keepdims=True)
df = pd.DataFrame(gamma_matrix, index=risk_labels_en, columns=risk_labels_en)
print(df.round(3))