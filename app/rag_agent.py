# import csv
# import os
# from sentence_transformers import SentenceTransformer, util
# import torch

# class MedicalRAG:
#     def __init__(self, data_path):
#         self.notes = []
#         # load notes
#         if os.path.exists(data_path):
#             with open(data_path, newline='', encoding='utf-8') as f:
#                 reader = csv.DictReader(f)
#                 for row in reader:
#                     self.notes.append(row.get("note", ""))
#         # embedding model (small, fast)
#         self.model = SentenceTransformer("all-MiniLM-L6-v2")
#         if self.notes:
#             self.embeddings = self.model.encode(self.notes, convert_to_tensor=True)
#         else:
#             self.embeddings = None

#     def retrieve(self, query, k=2):
#         if not self.embeddings or not self.notes:
#             return []
#         q_emb = self.model.encode(query, convert_to_tensor=True)
#         scores = util.cos_sim(q_emb, self.embeddings)[0]
#         topk = min(k, len(self.notes))
#         top_idx = torch.topk(scores, k=topk).indices.tolist()
#         return [self.notes[i] for i in top_idx]



# rag_agent.py
import os
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

class MedicalRAG:
    def __init__(self, data_path: str = None, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize RAG system.
        data_path: path to CSV containing medical notes.
        embedding_model_name: sentence-transformer model to compute embeddings.
        """
        self.notes = []
        self.embeddings = None

        # Load data if provided
        if data_path and os.path.exists(data_path):
            df = pd.read_csv(data_path)
            if 'note' not in df.columns:
                raise ValueError("CSV must have a 'note' column")
            self.notes = df['note'].tolist()
            # Initialize embedding model
            self.model = SentenceTransformer(embedding_model_name)
            # Compute embeddings safely
            self.embeddings = self.model.encode(self.notes, convert_to_tensor=True)
        else:
            self.model = SentenceTransformer(embedding_model_name)
            self.notes = []
            self.embeddings = None

    def retrieve(self, query: str, k: int = 3):
        """
        Retrieve top-k relevant notes for the query.
        Returns a list of note strings.
        """
        # Safety checks
        if self.embeddings is None or self.notes is None or len(self.notes) == 0:
            return []

        # Compute query embedding
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        
        # Compute cosine similarity
        cosine_scores = util.cos_sim(query_embedding, self.embeddings)  # shape: [1, num_notes]

        # Get top-k indices safely
        top_results = torch.topk(cosine_scores, k=min(k, len(self.notes)))
        top_indices = top_results.indices[0]  # extract tensor indices

        # Return the notes
        return [self.notes[idx] for idx in top_indices]

