"""Hugging Face tokenizer using Thinking Machines' native H200K ordinary-text encoder."""

from __future__ import annotations

import shutil
from pathlib import Path

from tokenizers import Tokenizer
from tml_renderers.tokenizers import H200kBaseChatTokenizer
from transformers import PreTrainedTokenizer


class NativeH200kTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"tokenizer_file": "tokenizer.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, tokenizer_file, **kwargs):
        self._file = Path(tokenizer_file)
        self._native = H200kBaseChatTokenizer()
        self._serialized = Tokenizer.from_file(str(self._file))
        self._vocab = self._serialized.get_vocab()
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return self._serialized.get_vocab_size(with_added_tokens=False)

    def get_vocab(self):
        return self._vocab | self.added_tokens_encoder

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_native"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._native = H200kBaseChatTokenizer()

    def _tokenize(self, text, **kwargs):
        return [self._serialized.id_to_token(i) for i in self._native.encode_ordinary(text)]

    def _convert_token_to_id(self, token):
        return self._vocab.get(token)

    def _convert_id_to_token(self, index):
        return self._serialized.id_to_token(index)

    def convert_tokens_to_string(self, tokens):
        return self._native.decode([self.convert_tokens_to_ids(t) for t in tokens])

    def save_vocabulary(self, save_directory, filename_prefix=None):
        name = f"{filename_prefix}-tokenizer.json" if filename_prefix else "tokenizer.json"
        path = Path(save_directory) / name
        if path.resolve() != self._file.resolve():
            shutil.copyfile(self._file, path)
        return (str(path),)
