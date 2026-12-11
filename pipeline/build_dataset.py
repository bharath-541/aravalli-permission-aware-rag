"""Build deterministic civil-engineering RAG material without LLM calls."""
import argparse
import json
import os
import random
import re
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = "karanjaWakaba/civil-engineering-gemma-data"


def passages():
    rows = load_dataset(SOURCE, split="train", streaming=True)
    for row in rows:
        for key in ("input", "context", "text", "output", "response", "answer"):
            value = row.get(key)
            if isinstance(value, str) and len(value.split()) >= 25:
                cleaned = re.sub(r"\s+", " ", value).strip()
                if cleaned:
                    yield cleaned
                break


def windows(words, size=160, overlap=20):
    for start in range(0, len(words) - size + 1, size - overlap):
        yield " ".join(words[start : start + size])


def build(total_chunks=9000, num_projects=900):
    if total_chunks < 300 or num_projects < 300:
        raise ValueError("At least 300 chunks and projects are required for distinct needles")
    random.seed(42)
    DATA.mkdir(exist_ok=True)
    tokenizer_path = hf_hub_download(
        repo_id="Qdrant/all-MiniLM-L6-v2-onnx", filename="tokenizer.json",
        cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.no_truncation()
    background_count = total_chunks - 300
    chunks = []
    buffer = []
    rejected = 0
    source = passages()
    while len(chunks) < background_count:
        while len(buffer) < 160:
            try:
                buffer.extend(next(source).split())
            except StopIteration:
                source = passages()
                buffer.extend(next(source).split())
        text = " ".join(buffer[:160])
        buffer = buffer[140:]
        if len(tokenizer.encode(text).ids) > 256:
            rejected += 1
            continue
        i = len(chunks)
        project_num = i % num_projects + 1
        chunks.append({
            "chunk_id": f"BG-{i+1:06d}", "text": text,
            "project_id": f"PRJ-{project_num:03d}",
            "client_id": f"CLI-{((project_num-1) % 150)+1:03d}",
            "confidentiality_level": "internal", "document_type": "engineering_passage",
        })
        if (i + 1) % 1000 == 0:
            print(f"Prepared {i+1}/{background_count} background chunks", flush=True)
    questions = []
    for i in range(300):
        project_num = i + 1
        project_id = f"PRJ-{project_num:03d}"
        spec_code = f"ARV-{i+1:03d}-{random.randrange(100000, 999999)}"
        pier_id = f"PIER-{random.randrange(1000,9999)}"
        grade = random.choice(["M30", "M35", "M40", "M45", "M50"])
        wind = round(random.uniform(1.20, 1.85), 2)
        seismic = round(random.uniform(1.05, 1.70), 2)
        settlement = random.randrange(12, 50)
        sentence = (f"The issued Aravalli design note for project {project_id} records specification "
                    f"{spec_code} for pier {pier_id}. The approved concrete grade is {grade}; "
                    f"the wind load factor is {wind}, the seismic factor is {seismic}, and "
                    f"maximum permitted settlement is {settlement} millimetres. ")
        filler = ("The structural engineer must verify foundation bearing capacity, reinforcement "
                  "detailing, material test reports, survey control, drainage, load combinations, "
                  "construction sequencing, and the signed design revision before site acceptance. ")
        text = (sentence + filler * 6).split()
        text = " ".join(text[:160])
        if len(tokenizer.encode(text).ids) > 256:
            raise ValueError(f"Needle {i+1} exceeds MiniLM's 256-token limit")
        chunk_id = f"NEEDLE-{i+1:03d}"
        chunks.append({
            "chunk_id": chunk_id, "text": text, "project_id": project_id,
            "client_id": f"CLI-{(i % 150)+1:03d}",
            "confidentiality_level": "confidential", "document_type": "design_specification",
        })
        question = (f"In {project_id}, what concrete grade and settlement limit apply to "
                    f"{spec_code} at {pier_id}?" if i < 150 else
                    f"What concrete grade and settlement limit apply to specification {spec_code} at {pier_id}?")
        questions.append({"question": question, "expected_chunk_id": chunk_id,
                          "expected_project_id": project_id})
    (DATA / "chunks.json").write_text(json.dumps(chunks, indent=2))
    (DATA / "eval_questions.json").write_text(json.dumps(questions, indent=2))
    print(f"Saved {len(chunks)} chunks and {len(questions)} questions to {DATA}; rejected {rejected} overlong passages")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-chunks", type=int, default=9000)
    p.add_argument("--num-projects", type=int, default=900)
    args = p.parse_args()
    build(args.total_chunks, args.num_projects)


if __name__ == "__main__":
    main()
