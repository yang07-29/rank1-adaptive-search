"""Exercise the actual upstream class on a tiny random CPU model; no benchmark claims."""
from pathlib import Path
import os
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_rank1 import load_source, TokenMeter


def main():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, AutoTokenizer
    torch.manual_seed(42)
    root = Path(sys.argv[1]).resolve()
    cls, get_prompt = load_source(root / "upstream/rank1", "transformers")
    tok = AutoTokenizer.from_pretrained(root / "models/rank1-1.5b", local_files_only=True)
    tiny = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                       num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                       bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    with tempfile.TemporaryDirectory() as tmp:
        tok.save_pretrained(tmp)
        Qwen2ForCausalLM(tiny).save_pretrained(tmp)
        model = cls(model_name_or_path=tmp, dataset_prompt=get_prompt("SciFact"), max_output_tokens=3)
        model.model = TokenMeter(model.model, model.true_token, model.false_token)
        probs = model.predict([("test", "doc", None), ("second", "slightly longer document", None)])
        assert len(probs) == 2 and all(0 <= p <= 1 for p in probs), probs
        assert model.model.tokens == [4, 4] and all(model.model.retry), model.model.tokens
        assert all(model.model.truncated)
        print("PASS: upstream class, two real forward paths and repair telemetry")


if __name__ == "__main__":
    main()
