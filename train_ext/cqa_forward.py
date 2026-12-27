"""CPU FP32 forward pass on two forums per shard, exactly 108 x 10 permitted scores."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE/"scripts"), str(BASE/"train_ext")]
from cqa_setup import FOLDER, GROUPS, N, TASK, file_for, require, save, selection
from evaluate import digest, read_json
from partial_rank import admission, inputs
from replay_ten import batches, check_scores
from run_rank1 import load_source, load_texts
from score_labels import prompt
from train_lora import collate, encode, label_ids

CAP = 4096
PARTS = 6
BATCH = 2


def fit(tokenizer, cls, question, doc):
    """Shorten only the passage, retokenizing to preserve the same final boundary."""
    def tokens(text):
        return encode(tokenizer, prompt(cls, TASK, question, text))
    original = tokens(doc)
    if len(original) <= CAP:
        return original, False
    # A fixed character-prefix search avoids splitting Unicode characters.
    require(len(tokens("")) < CAP, "The query alone exceeds the token budget")
    lo, hi = 0, len(doc)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if len(tokens(doc[:mid])) <= CAP:
            lo = mid
        else:
            hi = mid
    require(lo > 0, "Empty passage after truncation")
    return tokens(doc[:lo]), True


def read_calls(dest, g):
    ids = selection(dest)[g]
    path = dest/"retrieval"/(g+".json")
    data = read_json(path)
    model = BASE/"reports/11-pairwise/model.json"
    require(data["selection_sha256"] == digest(dest/"selection.json") and data["group"] == g and
            data["admission_sha256"] == digest(model) and list(data["queries"]) == ids, "Input drift")
    w = read_json(model)["retrieval_only"]["full"]["weights"]
    calls = {}
    for q, r in data["queries"].items():
        x = inputs(r["positions"], r["evidence"])
        calls[q] = admission(list(r["positions"]), x, w, 10)
        require(r["called"] == calls[q] and q not in r["positions"], "Wrong candidate plan")
    return calls


def run(root, part):
    import torch
    import transformers
    require(0 <= part < PARTS, "Wrong shard")
    groups = GROUPS[part::PARTS]
    dest = root/"results"/FOLDER
    jobs = {g: read_calls(dest, g) for g in groups}
    cfgpath = BASE/"reports/06-fiqa-rrf-bf16/config.json"
    conf = read_json(cfgpath)
    require(digest(cfgpath) == read_json(BASE/"reports/11-pairwise/manifest.json")["fiqa"]["config"],
            "Wrong model configuration")
    model_path = root/"results"/conf["model"]
    for filename, expected in conf["model_files"].items():
        require(digest(model_path/filename) == expected, "Different merged weights/tokenizer")
    cls, _ = load_source(root/"upstream/rank1", "transformers")
    tok = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    choices = label_ids(tok)
    require(choices == [895,830], "Unexpected answer token IDs")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    examples, shortened = {}, []
    for g, calls in jobs.items():
        queries = load_texts(file_for(root, g, "queries.jsonl"), set(calls))
        passages = load_texts(file_for(root, g, "corpus.jsonl"), {d for ds in calls.values() for d in ds}, True)
        for q, docs in calls.items():
            for d in docs:
                key = (g,q,d)
                ids, clipped = fit(tok, cls, queries[q], passages[d])
                examples[key] = ids
                if clipped:
                    shortened.append(key)
    lengths = {k:len(v) for k,v in examples.items()}
    require(len(examples) == 2*N*10 and max(lengths.values()) <= CAP, "Wrong scoring inputs")
    plan = batches(lengths, BATCH)
    tmp = dest/"parts"/str(part)
    options = dict(part=part, groups=groups, dtype="float32", device="cpu", batch=BATCH, max_length=CAP,
                   calls=len(examples), warmup_pairs=0, model_config_sha256=digest(cfgpath),
                   id_order="false,true", answer_ids=choices, task=TASK, threads=torch.get_num_threads(),
                   torch=str(torch.__version__), transformers=transformers.__version__,
                   source_sha256=digest(Path(__file__)), batches=len(plan), clipped=shortened,
                   retrieval={g:digest(dest/"retrieval"/(g+".json")) for g in groups},
                   useful_tokens=sum(lengths.values()), padded_slots=sum(len(b)*max(lengths[p] for p in b)
                                                                         for b in plan),
                   token_digest=hashlib.sha256(str(list(examples.items())).encode()).hexdigest())
    save(tmp/"settings.json", options)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, local_files_only=True).cpu().eval()
    values, seconds = {}, 0.
    with torch.inference_mode():
        for i, keys in enumerate(plan):
            path = tmp/f"{i:04d}.json"
            expected = list(map(list, keys))
            if not path.exists():
                t = time.perf_counter()
                x,_ = collate([(examples[p],[tok.eos_token_id]) for p in keys], pad, "cpu")
                require(x["logits_to_keep"] == 1, "Not a one-position classifier")
                logits = model(**x, use_cache=False).logits[:, -1, choices].float()
                scores = logits.softmax(-1)[:,1].tolist()
                elapsed = time.perf_counter()-t
                save(path, dict(keys=expected, scores=scores, seconds=elapsed))
            batch = read_json(path)
            require(batch["keys"] == expected and batch["seconds"] > 0 and
                    all(type(v) is float and 0 <= v <= 1 for v in batch["scores"]), "Corrupt batch")
            values.update(zip(keys, batch["scores"], strict=True))
            seconds += batch["seconds"]
            if (i+1) % 50 == 0:
                print("Pairs",len(values),"seconds",round(seconds,2),flush=True)
    for g, calls in jobs.items():
        group = {q:{d:values[g,q,d] for d in ds} for q,ds in calls.items()}
        check_scores(calls, group)
        save(dest/"scores"/(g+".json"), group)
    options.update(seconds=seconds, scores={g:digest(dest/"scores"/(g+".json")) for g in groups})
    save(dest/"telemetry"/f"{part}.json", options)
    print("Completed", part, groups, len(values), "pairs")


if __name__ == "__main__":
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--part", type=int, choices=range(PARTS), required=True)
    a = p.parse_args()
    folder = a.root/"results"/FOLDER/"parts"/str(a.part)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.root, a.part)
