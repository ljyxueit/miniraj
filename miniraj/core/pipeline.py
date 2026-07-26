import time
from typing import Callable, List, Tuple


class Pipeline:
     """Simple step-by-step pipeline orchestrator.
     
     Inspired by UltraRAG's MCP pipeline — each step is a callable
     that receives and returns a RAGContext.
     """
     def __init__(self, name: str = "pipeline"):
         self.name = name
         self._steps: List[Tuple[str, Callable]] = []

     def add_step(self, name: str, fn: Callable):
         self._steps.append((name, fn))
         return self

     def run(self, ctx) -> dict:
         print(f"\n{'='*60}")
         print(f"  Pipeline: {self.name}")
         print(f"{'='*60}")
         for name, fn in self._steps:
             t0 = time.time()
             print(f"\n  >>> [{name}]")
             try:
                 result = fn(ctx)
                 if result is not None:
                     ctx = result
             except Exception as e:
                 print(f"  [!] Step '{name}' failed: {e}")
                 import traceback
                 traceback.print_exc()
                 raise
             elapsed = time.time() - t0
             print(f"  <<< [{name}] done ({elapsed:.2f}s)")
         return ctx
