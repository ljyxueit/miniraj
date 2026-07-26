from typing import List
from miniraj.document.schema import SearchResult


class TextGenerator:
     """Text generation using a local model or API.
     
     Supports: HuggingFace models, Ollama, or OpenAI-compatible API.
     """

     def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                  backend: str = "huggingface", api_base: str = None,
                  api_key: str = None, device: str = "cpu"):
         self.model_name = model_name
         self.backend = backend
         self.api_base = api_base
         self.api_key = api_key
         self.device = device
         self._pipe = None

     def _lazy_load(self):
         if self._pipe is not None:
             return
         if self.backend == "huggingface":
             from transformers import AutoModelForCausalLM, AutoTokenizer
             import torch
             self._tokenizer = AutoTokenizer.from_pretrained(
                 self.model_name, trust_remote_code=True
             )
             self._model = AutoModelForCausalLM.from_pretrained(
                 self.model_name,
                 torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                 device_map=self.device,
                 trust_remote_code=True,
             )
         elif self.backend == "ollama":
             pass

     def generate(self, query: str, context: List[SearchResult],
                  system_prompt: str = None, max_new_tokens: int = 512) -> str:
         passages = "\n\n".join([f"[{i+1}] {r.text}" for i, r in enumerate(context)])

         if system_prompt is None:
             system_prompt = "你是一个智能问答助手。请基于提供的参考文档，准确、简洁地回答用户问题。"

         prompt = f"{system_prompt}\n\n参考文档：\n{passages}\n\n问题：{query}\n\n回答："

         if self.backend == "huggingface":
             self._lazy_load()
             inputs = self._tokenizer(prompt, return_tensors="pt")
             import torch
             with torch.no_grad():
                 outputs = self._model.generate(
                     **inputs,
                     max_new_tokens=max_new_tokens,
                     do_sample=True,
                     temperature=0.7,
                 )
             answer = self._tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
             return answer.strip()
         elif self.backend == "echo":
             return f"基于以下信息：{passages[:200]}...\n回答：这是模拟生成的答案。"
         return "[generator not configured]"

     def generate_stream(self, query: str, context: List[SearchResult],
                         system_prompt: str = None):
         yield self.generate(query, context, system_prompt)
