"""Bound transient tensor sizes for an interactive laptop. The benchmark uses Search unchanged."""

from .io import require
from .runtime import Search


class LaptopSearch(Search):
    """Keep the global allocation intact. Slice model execution, never query budgets."""

    def front(self, texts, candidates):
        # Live batches contain at most six queries. The cross-encoder is FP32.
        # Preserve the original ten-pair layout of a standalone request.
        require(len(texts) == len(candidates) > 0, "Invalid laptop batch")
        items, bill = [], {}
        for i, (text, candidate) in enumerate(zip(texts, candidates, strict=True)):
            (item,), counters = super().front([text], [candidate])
            item["key"] = str(i).zfill(5)
            items.append(item)
            for k, count in counters.items():
                bill[k] = bill.get(k, 0) + count
        return items, bill

    def batch_reader(self, rows):
        # Every individual prompt admitted by the full-text tokenizer fits.
        # Calls can be split internally but must return all scores in input order.
        from .decoder import score

        tok, base, head = self.reranker
        values, _ = score(base, head, rows, tok.pad_token_id, token_cap=4096)
        return values
