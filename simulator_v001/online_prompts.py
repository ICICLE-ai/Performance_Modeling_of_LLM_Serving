"""
Send prompts to a single vLLM endpoint — vLLM's internal DPLB
handles distribution across DP engines.

Sends prompts as batched requests. One thread sends, another waits
for the response.

Data source:
  --dummy-csv <path>                   Use dummy CSV (prompt, prompt_length, max_tokens per row)
  --dataset <name> --subject <subj>    Use HuggingFace dataset via BatchQuestionLoader
  (default)                            Use built-in demo prompts

Usage:
  python online_prompts.py --port 8000 [--model MODEL] [--batch 12] [--total 24]
  python online_prompts.py --port 8000 --dataset trivia_qa --subject rc --batch 32 --total 320
  python online_prompts.py --port 8000 --dummy-csv dummy_data/100_64_512_32_256.csv --batch 10
"""

import csv
import json
import math
import sys
import time
import threading
import urllib.request
import urllib.error

def parse_args():
    args = {
        "model": "ibm-research/PowerMoE-3b",
        "max_tokens": 256,
        "temperature": 0.7,
        "port": 8000,
        "batch": 12,
        "total": 24,
        "delay": 1.0,
        "dataset": None,
        "subject": None,
        "split": "train",
        "field": "question",
        "dummy_csv": None,
        "quiet": False,
        "stream": False,
        "ignore_eos": True,   # decode runs to max_tokens; set --no-ignore-eos to honor EOS
    }
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--quiet":
            args["quiet"] = True
            i += 1
            continue
        if arg == "--stream":
            args["stream"] = True
            i += 1
            continue
        if arg == "--ignore-eos":
            args["ignore_eos"] = True
            i += 1
            continue
        if arg == "--no-ignore-eos":
            args["ignore_eos"] = False
            i += 1
            continue
        for key, cast in [
            ("port", int), ("model", str), ("batch", int), ("total", int),
            ("delay", float), ("dataset", str), ("subject", str),
            ("split", str), ("field", str), ("max-tokens", int),
            ("dummy-csv", str),
        ]:
            flag = f"--{key}"
            attr = key.replace("-", "_")
            if arg == flag and i + 1 < len(sys.argv):
                args[attr] = cast(sys.argv[i + 1]); i += 2; break
            elif arg.startswith(f"{flag}="):
                args[attr] = cast(arg.split("=", 1)[1]); i += 1; break
        else:
            i += 1
    return args


def send_batch(endpoint, model, prompts, max_tokens, temperature, ignore_eos=True):
    """Send a list of prompts in one batched request (shared max_tokens). Returns list of completions."""
    payload = json.dumps({
        "model": model,
        "prompt": prompts,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
    }).encode()
    req = urllib.request.Request(
        f"{endpoint}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    choices = sorted(resp["choices"], key=lambda c: c["index"])
    return [c["text"] for c in choices]



def send_single(endpoint, model, prompt, max_tokens, temperature, ignore_eos=True, stream=False):
    """Send a single prompt with its own max_tokens. Returns completion text."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
        "stream": stream,
    }).encode()
    req = urllib.request.Request(
        f"{endpoint}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    resp_raw = urllib.request.urlopen(req, timeout=1800)
    if stream:
        # Read SSE stream, collect text chunks
        chunks = []
        for line in resp_raw:
            line = line.decode().strip()
            if not line or not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            text = chunk["choices"][0].get("text", "")
            if text:
                chunks.append(text)
        return "".join(chunks)
    else:
        resp = json.loads(resp_raw.read())
        return resp["choices"][0]["text"]


def load_dummy_csv(path):
    """Load dummy CSV and return list of dicts with 'prompt' and 'max_tokens'."""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "prompt": row["prompt"],
                "max_tokens": int(row["max_tokens"]),
            })
    return rows


def main():
    args = parse_args()
    endpoint = f"http://localhost:{args['port']}"
    batch_size = args["batch"]
    total = args["total"]
    delay = args["delay"]
    model = args["model"]
    quiet = args["quiet"]
    stream = args["stream"]
    max_tokens = args["max_tokens"]
    temperature = args["temperature"]
    ignore_eos = args["ignore_eos"]
    rounds = math.ceil(total / batch_size)

    DEFAULT_PROMPTS = [
        "Hello, who are you?",
        "What is tensor parallelism?",
        "Explain pipeline parallelism in one sentence.",
        "What are the benefits of expert parallelism in MoE models?",
        "Describe how data parallelism works in distributed training.",
        "What is the difference between prefill and decode in LLM inference?",
        "Explain the concept of KV cache in transformer models.",
        "How does InfiniBand improve GPU communication?",
        "What is CUDA graph capture and why is it useful?",
        "Summarize the key challenges of multi-node LLM serving.",
        "What is FlashAttention and how does it reduce memory usage?",
        "Explain the role of NCCL in distributed GPU computing.",
    ]

    # ── Load prompts ──
    use_dummy = args["dummy_csv"] is not None

    if use_dummy:
        dummy_rows = load_dummy_csv(args["dummy_csv"])
        if total > len(dummy_rows):
            total = len(dummy_rows)
        dummy_rows = dummy_rows[:total]
        rounds = math.ceil(total / batch_size)
        # Split into batches of dicts (each has 'prompt' and 'max_tokens')
        batches = []
        for r in range(rounds):
            start = r * batch_size
            end = min(start + batch_size, total)
            batches.append(dummy_rows[start:end])
        source = f"dummy_csv={args['dummy_csv']}"
    elif args["dataset"] is not None:
        from dataloader import BatchQuestionLoader
        loader = BatchQuestionLoader(
            dataset_name=args["dataset"],
            subject=args["subject"],
            split=args["split"],
            batch_size=batch_size,
            field=args["field"],
        )
        batches = []
        remaining = total
        for _ in range(rounds):
            batch = loader.next_batch()
            if batch is None:
                loader.reset()
                batch = loader.next_batch()
            if len(batch) > remaining:
                batch = batch[:remaining]
            batches.append(batch)
            remaining -= len(batch)
        source = f"dataset={args['dataset']}/{args['subject']} split={args['split']}"
    else:
        batches = []
        remaining = total
        for _ in range(rounds):
            size = min(batch_size, remaining)
            batch = [DEFAULT_PROMPTS[j % len(DEFAULT_PROMPTS)] for j in range(size)]
            batches.append(batch)
            remaining -= size
        source = "built-in prompts"

    actual_total = sum(len(b) for b in batches)
    print(f"Endpoint: {endpoint}")
    print(f"Source: {source}")
    print(f"Batch size: {batch_size}, Rounds: {rounds}, "
          f"Total prompts: {actual_total}")
    if use_dummy:
        print(f"Max tokens: per-prompt (from CSV), Delay: {delay}s, "
              f"Stream: {stream}, ignore_eos: {ignore_eos}")
    else:
        print(f"Max tokens: {max_tokens}, Delay: {delay}s, "
              f"Stream: {stream}, ignore_eos: {ignore_eos}")
    print()

    from concurrent.futures import ThreadPoolExecutor

    futures = {}
    pool = ThreadPoolExecutor(max_workers=max(actual_total, 1))

    def sender():
        for r in range(rounds):
            if r > 0:
                print(f"--- waiting {delay}s before round {r+1} ---", flush=True)
                time.sleep(delay)
            print(f"[sender] Round {r+1}: sending {len(batches[r])} prompts ...",
                  flush=True)
            if use_dummy:
                # Send each prompt concurrently with its own max_tokens
                prompt_futures = []
                for row in batches[r]:
                    f = pool.submit(
                        send_single, endpoint, model,
                        row["prompt"], row["max_tokens"], temperature,
                        ignore_eos, stream)
                    prompt_futures.append((row, f))
                futures[r] = prompt_futures
            else:
                futures[r] = pool.submit(
                    send_batch, endpoint, model, batches[r], max_tokens, temperature,
                    ignore_eos)

    def receiver():
        for r in range(rounds):
            while r not in futures:
                time.sleep(0.01)
            try:
                if use_dummy:
                    for row, f in futures[r]:
                        text = f.result()
                        if not quiet:
                            print(f">>> [round {r+1}] (max_tokens={row['max_tokens']}) "
                                  f"{row['prompt'][:80]}...", flush=True)
                            print(f"    [{text}\n", flush=True)
                    if quiet:
                        print(f"[receiver] Round {r+1}: {len(futures[r])} responses received.", flush=True)
                else:
                    results = futures[r].result()
                    if not quiet:
                        for prompt, text in zip(batches[r], results):
                            print(f">>> [round {r+1}] {prompt}", flush=True)
                            print(f"    [{text}\n", flush=True)
                    else:
                        print(f"[receiver] Round {r+1}: {len(results)} responses received.", flush=True)
            except Exception as e:
                print(f"[round {r+1}] ERROR: {e}\n", flush=True)

    sender_thread = threading.Thread(target=sender, name="prompt-sender")
    receiver_thread = threading.Thread(target=receiver, name="prompt-receiver")

    sender_thread.start()
    receiver_thread.start()

    sender_thread.join()
    receiver_thread.join()
    pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
