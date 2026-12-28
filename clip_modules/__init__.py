from clip.simple_tokenizer import SimpleTokenizer as _SimpleTokenizer
from .model_loader import load

SimpleTokenizer = _SimpleTokenizer()

__all__ = ["SimpleTokenizer", "load"]
