from typing import List
from miniraj.document.schema import SearchResult


class MultimodalGenerator:
     """Multimodal generation using Qwen-VL (千问多模态).
     
     Supports image + text inputs for visual question answering.
     Falls back gracefully if Qwen model is not available.
     """

     def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                  device: str = "cpu", max_images: int = 3):
         self.model_name = model_name
         self.device = device
         self.max_images = max_images
         self._processor = None
         self._model = None

     def _lazy_load(self):
         if self._model is not None:
             return
         try:
             from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
             import torch
             print(f"    Loading Qwen-VL model: {self.model_name}")
             self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                 self.model_name,
                 torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                 device_map=self.device,
                 trust_remote_code=True,
             )
             self._processor = AutoProcessor.from_pretrained(
                 self.model_name, trust_remote_code=True
             )
         except (ImportError, OSError) as e:
             print(f"    [!] Qwen-VL not available ({e}), using text-only fallback")
             self._model = None

     def generate(self, query: str, context: List[SearchResult],
                  system_prompt: str = None, max_new_tokens: int = 512) -> str:
         # Collect images from context
         image_paths = []
         for r in context[:self.max_images]:
             image_paths.extend(r.image_paths)
         image_paths = image_paths[:self.max_images]

         if image_paths and self._try_load_qwen():
             return self._generate_multimodal(query, context, image_paths, max_new_tokens)
         else:
             return self._generate_text_only(query, context, max_new_tokens)

     def _try_load_qwen(self) -> bool:
         if self._model is not None:
             return True
         try:
             self._lazy_load()
         except Exception:
             pass
         return self._model is not None

     def _generate_multimodal(self, query: str, context: List[SearchResult],
                               image_paths: List[str], max_new_tokens: int) -> str:
         passages = "\n\n".join([f"[{i+1}] {r.text}" for i, r in enumerate(context)])

         messages = [
             {
                 "role": "user",
                 "content": [
                     {"type": "image", "image": p} for p in image_paths
                 ] + [
                     {"type": "text", "text": (
                         f"参考文档：\n{passages}\n\n"
                         f"请结合文档和图片内容回答：{query}"
                     )}
                 ]
             }
         ]

         text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
         image_inputs = []
         for p in image_paths:
             from PIL import Image
             image_inputs.append(Image.open(p).convert("RGB"))

         inputs = self._processor(
             text=[text],
             images=image_inputs if image_inputs else None,
             padding=True,
             return_tensors="pt",
         )

         import torch
         inputs = {k: v.to(self._model.device) for k, v in inputs.items() if hasattr(v, "to")}

         with torch.no_grad():
             outputs = self._model.generate(
                 **inputs,
                 max_new_tokens=max_new_tokens,
                 do_sample=True,
                 temperature=0.7,
             )
         response = self._processor.decode(outputs[0], skip_special_tokens=True)
         # Extract assistant response after the last user/generated content
         if "assistant" in response.lower():
             parts = response.lower().split("assistant")
             response = parts[-1].strip()
         return response.strip()

     def _generate_text_only(self, query: str, context: List[SearchResult],
                              max_new_tokens: int) -> str:
         passages = "\n\n".join([f"[{i+1}] {r.text}" for i, r in enumerate(context)])
         prompt = (
             f"你是一个智能问答助手，可以阅读文档和图片内容。\n\n"
             f"参考文档：\n{passages}\n\n"
             f"问题：{query}\n\n"
             f"回答："
         )

         self._lazy_load()
         if self._model is not None:
             text = self._processor.apply_chat_template(
                 [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                 tokenize=False, add_generation_prompt=True,
             )
             inputs = self._processor(text=[text], padding=True, return_tensors="pt")
             import torch
             inputs = {k: v.to(self._model.device) for k, v in inputs.items() if hasattr(v, "to")}
             with torch.no_grad():
                 outputs = self._model.generate(
                     **inputs, max_new_tokens=max_new_tokens,
                     do_sample=True, temperature=0.7,
                 )
             response = self._processor.decode(outputs[0], skip_special_tokens=True)
             if "assistant" in response.lower():
                 parts = response.lower().split("assistant")
                 response = parts[-1].strip()
             return response.strip()

         return f"【多模态生成（模拟）】\n问题：{query}\n参考文档：{passages[:300]}...\n回答：这是基于文档和图片的模拟回答。"
