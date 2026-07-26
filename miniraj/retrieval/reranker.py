import os
os.environ['HF_HUB_OFFLINE'] = '1'

from typing import List
from miniraj.document.schema import SearchResult


class Reranker:
    def __init__(self, model_name='BAAI/bge-reranker-v2-m3', device='cpu'):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._tokenizer = None
        self._fallback = False

    def _lazy_load(self):
        if self._model is not None:
            return
        if self._fallback:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, device_map=self.device,
            )
            self._model.eval()
        except Exception as e:
            print('    Reranker load failed: ' + str(e)[:60])
            self._fallback = True

    def rerank(self, query, candidates, top_k=5):
        if not candidates:
            return []
        self._lazy_load()
        if self._fallback or self._model is None:
            return candidates[:top_k]

        pairs = [(query, c.text) for c in candidates]
        import torch
        inputs = self._tokenizer(
            pairs, padding=True, truncation=True, max_length=512, return_tensors='pt',
        )
        with torch.no_grad():
            outputs = self._model(**inputs)
            scores = outputs.logits.squeeze(-1).tolist()

        if isinstance(scores, float):
            scores = [scores]

        for c, s in zip(candidates, scores):
            c.score = float(s)

        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]

    def rerank_with_images(self, query, candidates, top_k=5):
        return self.rerank(query, candidates, top_k)
