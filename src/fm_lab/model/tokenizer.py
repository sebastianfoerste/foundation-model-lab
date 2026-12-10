"""Custom Byte-Level BPE tokenizer trained from scratch on the FrontierMicro corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: list[str] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<system>",
    "<user>",
    "<assistant>",
    "<cite>",
]


class FrontierTokenizer:
    """Thin wrapper over HuggingFace `tokenizers` Byte-Level BPE with chat formatting."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id = self._require_id("<pad>")
        self.bos_id = self._require_id("<bos>")
        self.eos_id = self._require_id("<eos>")
        self.system_id = self._require_id("<system>")
        self.user_id = self._require_id("<user>")
        self.assistant_id = self._require_id("<assistant>")
        self.cite_id = self._require_id("<cite>")

    def _require_id(self, token: str) -> int:
        tok_id = self._tok.token_to_id(token)
        if tok_id is None:
            raise ValueError(f"Special token {token!r} missing from vocabulary")
        return int(tok_id)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int = 1536,
        min_frequency: int = 2,
    ) -> FrontierTokenizer:
        tok = Tokenizer(models.BPE(unk_token="<pad>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(target))
        return target

    @classmethod
    def load(cls, path: str | Path) -> FrontierTokenizer:
        tok = Tokenizer.from_file(str(path))
        return cls(tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(self._tok.encode(text).ids)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        text = self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)
        if skip_special_tokens:
            text = text.replace("</cite>", "").replace("<cite>", "")
        return text

    def id_to_piece(self, token_id: int) -> str:
        piece = self._tok.id_to_token(int(token_id))
        if piece is None:
            return f"<unk:{token_id}>"
        if piece in SPECIAL_TOKENS:
            return piece
        decoded = self._tok.decode([int(token_id)], skip_special_tokens=False)
        return decoded if decoded else piece

    def format_chat(self, system: str, user: str, assistant: str | None = None) -> tuple[list[int], int]:
        """Encode `<bos><system>...<user>...<assistant>...(<eos>)` and return (ids, prompt_len)."""
        prompt_text = f"<system>\n{system.strip()}\n<user>\n{user.strip()}\n<assistant>\n"
        prompt_ids = [self.bos_id] + self.encode(prompt_text)
        if assistant is None:
            return prompt_ids, len(prompt_ids)
        answer_ids = self.encode(assistant.strip(), add_eos=True)
        return prompt_ids + answer_ids, len(prompt_ids)

    def inspect_tokens(self, text: str) -> dict[str, Any]:
        """Return token-by-token segmentation, byte lengths, and compression metrics."""
        enc = self._tok.encode(text)
        items: list[dict[str, Any]] = []
        for idx, (tid, raw_piece, offsets) in enumerate(zip(enc.ids, enc.tokens, enc.offsets)):
            decoded = self.id_to_piece(tid)
            items.append(
                {
                    "index": idx,
                    "id": int(tid),
                    "rawToken": raw_piece,
                    "text": decoded,
                    "isSpecial": raw_piece in SPECIAL_TOKENS,
                    "bytes": len(decoded.encode("utf-8")),
                    "start": int(offsets[0]),
                    "end": int(offsets[1]),
                }
            )
        n_tokens = len(items)
        n_chars = len(text)
        n_bytes = len(text.encode("utf-8"))
        return {
            "text": text,
            "vocabSize": self.vocab_size,
            "tokenCount": n_tokens,
            "charCount": n_chars,
            "byteCount": n_bytes,
            "charsPerToken": round(n_chars / max(1, n_tokens), 3),
            "bytesPerToken": round(n_bytes / max(1, n_tokens), 3),
            "tokens": items,
        }
