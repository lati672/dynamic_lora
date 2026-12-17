"""Build one content-addressed Dolma probe without changing v1 data."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from collections import Counter
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "outputs/continual_v1_20261215"
OUT = ROOT / "outputs/continual_v2_20261216"
D = OUT / "dolma"
REV = "7f48140530a023e9ea4c5cfb141160922727d4d3"
MODEL = "af6a6dca516345fb14a83f1bea1694a5d0dc930d"
DATA = "ec8f2c32e77261e009527ef8c2e166b1a158c0726de38b03fef73cb4d49a6c10"


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    D.mkdir(parents=True, exist_ok=True)
    lock = read(V1/"source_lock.json")["model"]
    assert lock["revision"] == MODEL and sha(V1/"data_manifest.json") == DATA
    model = Path(lock["local_path"])
    meta = read(model/"training_metadata.json")
    assert (meta["dataset_id"], meta["dataset_config"], meta["num_documents"],
            meta["seed"], meta["shuffle_buffer_size"], meta["max_length"]) == (
                "allenai/dolma", "v1_6-sample", 20000, 42, 10000, 1024)
    url_file = Path(hf_hub_download(repo_id=meta["dataset_id"], repo_type="dataset",
                     revision=REV, filename="urls/v1_6-sample.txt"))
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.truncation_side = tok.padding_side = "right"
    conf = dict(dataset=meta["dataset_id"], config=meta["dataset_config"], revision=REV,
                urls_sha256=sha(url_file), tokenizer={p.name:sha(p) for p in model.glob("tokenizer*") if p.is_file()},
                model_revision=MODEL, seed=42, buffer=10000, skip=20000, max_length=1024,
                versions={k:version(k) for k in ("datasets","transformers","torch","huggingface_hub","tokenizers")},
                cache_builder=sha(Path(__file__)))
    mp = D/"cache_manifest.json"
    if mp.exists():
        old = read(mp)
        assert old["config"] == conf and old["tokens_sha256"] == sha(D/"tokens.json")
        assert old["excluded_sha256"] == sha(D/"reconstructed.json")
        print("Validated existing probe", old["N"])
        return
    urls = [u.strip() for u in url_file.read_text().splitlines() if u.strip()]
    print("Opening stream", REV, len(urls))
    stream = load_dataset("json", data_files={"train":urls}, split="train", streaming=True)
    rows = (r for r in stream.shuffle(seed=42, buffer_size=10000) if str(r.get("text","")).strip())
    ids, hashes, excluded, probe = set(), set(), [], []
    skipped = Counter()
    count = 0
    for i, row in enumerate(rows):
        text = row["text"]
        docid = str(row.get("id") or "").strip()
        h = digest(" ".join(unicodedata.normalize("NFC", text).split()))
        if i >= 20000 and ((docid and docid in ids) or h in hashes):
            skipped["duplicate_id" if docid and docid in ids else "duplicate_hash"] += 1
            continue
        tokens = tok(text, truncation=True, max_length=1024, return_attention_mask=True)
        n = len(tokens.input_ids)-1
        if i >= 20000 and n <= 0:
            skipped["too_short"] += 1
            continue
        if docid:
            ids.add(docid)
        hashes.add(h)
        if i < 20000:
            count += max(n, 0)
            excluded.append([docid, h])
        else:
            probe.append(dict(index=i, id=docid, sha256=h, source=str(row.get("source") or "unknown"),
                              ids=tokens.input_ids, mask=tokens.attention_mask))
        if (i+1)%2000 == 0:
            print("Usable stream positions", i+1, "training token count", count)
        if len(probe) == 1000:
            break
    assert len(excluded) == 20000 and len(probe) == 1000
    write(D/"reconstructed.json", excluded)
    write(D/"tokens.json", probe)
    expected = meta["epoch_losses"][0]["predicted_tokens"]
    info = dict(config=conf, label="fixed Dolma probe; original document identities unverified",
                training_tokens=count, recorded_tokens=expected, token_count_matches=count==expected,
                skipped=dict(skipped), sources=dict(Counter(r["source"] for r in probe)),
                documents=len(probe), N=sum(len(r["ids"])-1 for r in probe),
                tokens_sha256=sha(D/"tokens.json"), excluded_sha256=sha(D/"reconstructed.json"))
    write(mp, info)
    print("CACHE READY", json.dumps(info))


if __name__ == "__main__":
    main()
