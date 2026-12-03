"""Step 2 (commercial models). Run prompts.jsonl through the OpenAI and Anthropic Batch APIs (50% off).

    export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY=...  (never commit or paste keys)
    python experiment/api_run.py smoke   --model haiku --n 20     # 20 realtime calls, full price, to check settings
    python experiment/api_run.py run     --model haiku --sample   # 240-prompt sample through the batch API
    python experiment/api_run.py run     --model haiku            # everything else; resumes automatically
    python experiment/api_run.py status  --model haiku            # what is queued / finished
    python experiment/api_run.py realtime --model gpt6luna        # no batch: 32 requests at once, full price, fast

`realtime` skips prompts already answered or still inside a submitted batch, saves every 50 answers,
retries rate-limit errors with backoff, and can be stopped and rerun at any time. Lower --workers if the
account keeps hitting its rate limit.

`run` submits batches, polls every --poll seconds, collects finished batches and submits more until every
prompt has an answer. It is safe to stop (Ctrl-C, closed laptop) and start again: finished answers are in
outputs_<model>.jsonl, in-flight batches are listed in api_state_<model>.json, and nothing is sent twice.
`submit` and `collect` do one step each, for running by hand.

Output (in results/<model>/): outputs_<model>.jsonl in the same format as run.py (validate.py reads it unchanged),
run_meta_<model>.json, and api_state_<model>.json.

Settings: no system prompt, default sampling (both APIs fix or default temperature for these models),
max output 2048 tokens (4096 for haiku).
  gpt5mini: gpt-5-mini-2025-08-07, reasoning_effort=minimal (GPT-5 models always reason; minimal is the
            lowest setting). OpenAI shuts this model down on 2026-12-11.
  gpt6luna: gpt-6-luna, reasoning_effort=none. Newest low-cost OpenAI model (Sept 2026); replaces gpt5mini.
  luna:     gpt-5.6-luna, reasoning_effort=none. Older low-cost tier, kept as a fallback.
  haiku:    claude-haiku-5-5, max 4096 output tokens. Haiku 5.5 runs adaptive thinking by default and this
            setting leaves it on (thinking tokens count toward max_tokens; at 2048 about half were cut off).
            Add thinking={"type": "disabled"} to params to turn it off.
The prompt's seed is stored with each answer; it is sent to OpenAI only with --send-seed, because
reasoning models may reject it, and Anthropic has no seed parameter.
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
PROMPTS = os.path.join(ROOT, "experiment", "prompts.jsonl")

MODELS = {
    "gpt5mini": dict(provider="openai", model_id="gpt-5-mini-2025-08-07",
                     params=dict(max_completion_tokens=2048, reasoning_effort="minimal"),
                     batch_size=5000, max_active=1),  # tier 1 queue limit is about 5M input tokens
    "gpt6luna": dict(provider="openai", model_id="gpt-6-luna",
                     params=dict(max_completion_tokens=2048, reasoning_effort="none"),
                     batch_size=3000, max_active=3),  # ~3M input tokens queued, under the tier 1 limit
    "luna": dict(provider="openai", model_id="gpt-5.6-luna",
                 params=dict(max_completion_tokens=2048, reasoning_effort="none"),
                 batch_size=5000, max_active=1),
    "haiku": dict(provider="anthropic", model_id="claude-haiku-5-5",
                  params=dict(max_tokens=4096),  # about half of Haiku's answers hit 2048
                  batch_size=10000, max_active=4),
}
FINISH = {"stop": "stop", "length": "length", "end_turn": "stop", "stop_sequence": "stop",
          "max_tokens": "length", "content_filter": "content_filter", "refusal": "refusal"}
OPEN = {"validating", "in_progress", "finalizing", "cancelling", "submitted"}  # OpenAI + our own
MAX_TRIES = 3


# ---------- helpers ----------

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def custom_id(prompt_id):
    # Both APIs need a short id; Anthropic allows only [a-zA-Z0-9_-]{1,64}
    return "p" + hashlib.sha1(prompt_id.encode()).hexdigest()[:24]


def load_done(path):
    """prompt_ids already answered, from outputs_<model>.jsonl and/or its compressed copy (.jsonl.gz)."""
    done = set()
    for p in (path, path + ".gz"):
        if not os.path.exists(p):
            continue
        with (gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["prompt_id"])
                except (json.JSONDecodeError, KeyError):
                    pass  # a half-written last line from a crash; that prompt is rerun
    return done


def select(prompts, sample):
    if sample:  # same sample as run.py --sample
        prompts = [p for p in prompts if (p["condition"] == "main" and p["pair_id"] == 0 and p["repeat"] == 0)
                   or (p["condition"] == "baseline" and p["repeat"] < 20)]
    return prompts


class Run:
    def __init__(self, args):
        self.args = args
        self.name = args.model
        self.cfg = dict(MODELS[args.model])
        if args.model_id:
            self.cfg["model_id"] = args.model_id
        self.provider = self.cfg["provider"]
        args.outdir = args.outdir or os.path.join(ROOT, "results", args.model)
        os.makedirs(args.outdir, exist_ok=True)
        self.out_path = os.path.join(args.outdir, f"outputs_{self.name}.jsonl")
        self.state_path = os.path.join(args.outdir, f"api_state_{self.name}.json")
        self.meta_path = os.path.join(args.outdir, f"run_meta_{self.name}.json")
        self.prompts = [json.loads(l) for l in open(args.prompts)]
        self.by_cid = {custom_id(p["prompt_id"]): p for p in self.prompts}
        assert len(self.by_cid) == len(self.prompts), "custom_id collision"
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else \
            dict(model=self.name, batches=[], tries={})
        self.client = get_client(self.provider)
        self.allowed = None

    # ----- state -----
    def save_state(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.state, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def write_meta(self, mode):
        runs = json.load(open(self.meta_path)) if os.path.exists(self.meta_path) else []
        sdk = __import__("openai" if self.provider == "openai" else "anthropic")
        runs.append(dict(model=self.name, provider=self.provider, model_id=self.cfg["model_id"],
                         params=self.cfg["params"], send_seed=self.args.send_seed, mode=mode,
                         sdk_version=getattr(sdk, "__version__", "?"), python=platform.python_version(),
                         host=platform.node(), started=now()))
        json.dump(runs, open(self.meta_path, "w"), indent=2)

    def in_flight(self):
        ids = set()
        for b in self.state["batches"]:
            if not b.get("collected"):
                ids.update(b["custom_ids"])
        return ids

    def pending(self):
        done = load_done(self.out_path)
        busy = self.in_flight()
        tries = self.state["tries"]
        todo, gave_up = [], 0
        for p in select(self.prompts, self.args.sample):
            cid = custom_id(p["prompt_id"])
            if p["prompt_id"] in done or cid in busy:
                continue
            if tries.get(cid, 0) >= MAX_TRIES:
                gave_up += 1
                continue
            todo.append(p)
        if self.args.limit:  # fixed on the first call, so `run --limit N` stops after N prompts
            if self.allowed is None:
                self.allowed = {p["prompt_id"] for p in todo[:self.args.limit]}
            todo = [p for p in todo if p["prompt_id"] in self.allowed]
        return todo, gave_up

    # ----- requests -----
    def body(self, p):
        msgs = [{"role": "user", "content": p["prompt"]}]
        b = dict(model=self.cfg["model_id"], messages=msgs, **self.cfg["params"])
        if self.provider == "openai" and self.args.send_seed:
            b["seed"] = p["seed"]
        return b

    def record(self, p, text, finish, n_in, n_out, n_reason, returned_model, via, batch_id=None):
        return dict(prompt_id=p["prompt_id"], model=self.name, repo=self.cfg["model_id"],
                    revision=returned_model or self.cfg["model_id"], seed=p["seed"], text=text or "",
                    finish_reason=FINISH.get(finish, finish), n_prompt_tokens=n_in, n_output_tokens=n_out,
                    n_reasoning_tokens=n_reason, via=via, batch_id=batch_id, time=now())

    def parse_openai(self, p, body, via, batch_id=None):
        ch = body["choices"][0]
        u = body.get("usage") or {}
        det = u.get("completion_tokens_details") or {}
        return self.record(p, ch["message"].get("content"), ch.get("finish_reason"), u.get("prompt_tokens"),
                           u.get("completion_tokens"), det.get("reasoning_tokens"), body.get("model"),
                           via, batch_id)

    def parse_anthropic(self, p, msg, via, batch_id=None):
        text = "".join(c.text for c in msg.content if getattr(c, "type", "") == "text")
        return self.record(p, text, msg.stop_reason, msg.usage.input_tokens, msg.usage.output_tokens,
                           None, msg.model, via, batch_id)

    def append(self, recs):
        if not recs:
            return
        with open(self.out_path, "a") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # ----- smoke test (realtime, full price) -----
    def smoke(self):
        todo, _ = self.pending()
        todo = todo[:self.args.n]
        print(f"realtime smoke test: {len(todo)} prompts -> {self.out_path}")
        self.write_meta("realtime")
        for i, p in enumerate(todo, 1):
            b = self.body(p)
            if self.provider == "openai":
                r = self.client.chat.completions.create(**b)
                rec = self.parse_openai(p, r.model_dump(), "realtime")
            else:
                rec = self.parse_anthropic(p, self.client.messages.create(**b), "realtime")
            self.append([rec])
            print(f"[{i}/{len(todo)}] {p['prompt_id']}: {rec['finish_reason']}, {rec['n_output_tokens']} tok"
                  + (f" ({rec['n_reasoning_tokens']} reasoning)" if rec["n_reasoning_tokens"] else ""))
        if todo:
            print("\nlast answer:\n" + rec["text"][:1500])

    # ----- realtime, many requests at once (full price, fast) -----
    def call_one(self, p):
        """One realtime request with retries on rate limits and server errors."""
        b = self.body(p)
        for attempt in range(8):
            try:
                if self.provider == "openai":
                    r = self.client.chat.completions.create(**b)
                    return self.parse_openai(p, r.model_dump(), "realtime")
                return self.parse_anthropic(p, self.client.messages.create(**b), "realtime")
            except Exception as e:  # rate limit, overload, timeout, connection reset
                name = type(e).__name__
                status = getattr(e, "status_code", None)
                if status in (400, 401, 403, 404) or name in ("BadRequestError", "AuthenticationError",
                                                              "PermissionDeniedError", "NotFoundError"):
                    raise  # a real error in the request or key: stop instead of retrying
                time.sleep(min(60, 2 ** attempt) + random.random())
        return None

    def realtime(self):
        from concurrent.futures import ThreadPoolExecutor, as_completed
        todo, gave_up = self.pending()
        busy = len(self.in_flight())
        print(f"realtime: {len(todo)} prompts, {self.args.workers} at once -> {self.out_path}"
              + (f" (skipping {busy} prompts still in a submitted batch)" if busy else ""))
        self.write_meta("realtime")
        t0, done, failed = time.time(), 0, 0
        buf = []
        with ThreadPoolExecutor(max_workers=self.args.workers) as ex:
            futs = [ex.submit(self.call_one, p) for p in todo]
            try:
                for f in as_completed(futs):
                    rec = f.result()
                    if rec is None:
                        failed += 1
                        continue
                    buf.append(rec)
                    done += 1
                    if len(buf) >= 50:
                        self.append(buf)
                        buf = []
                    if done % 200 == 0:
                        rate = done / (time.time() - t0) * 3600
                        eta = (len(todo) - done - failed) / rate if rate else 0
                        print(f"[{now()}] {done}/{len(todo)} saved | {rate:.0f}/hour | ETA {eta:.1f} h", flush=True)
            except KeyboardInterrupt:
                print("stopping; answers so far are saved, rerun to continue")
                for f in futs:
                    f.cancel()
            finally:
                self.append(buf)
        print(f"done: {done} saved, {failed} failed after retries (rerun to retry them)")

    # ----- batch -----
    def open_batches(self):
        return [b for b in self.state["batches"] if not b.get("collected")]

    def submit(self, max_new=None):
        todo, gave_up = self.pending()
        if gave_up:
            print(f"[warn] {gave_up} prompts failed {MAX_TRIES} times and are skipped")
        max_active = self.args.max_active or self.cfg["max_active"]
        room = max_active - len(self.open_batches()) if max_new is None else max_new
        size = self.args.batch_size or self.cfg["batch_size"]
        n_new = 0
        while todo and room > 0:
            chunk, todo = todo[:size], todo[size:]
            cids = [custom_id(p["prompt_id"]) for p in chunk]
            try:
                bid = self._create(chunk, cids)
            except Exception as e:
                print(f"[error] batch not created: {e}")
                break
            self.state["batches"].append(dict(id=bid, n=len(chunk), submitted=now(), status="submitted",
                                              collected=False, custom_ids=cids))
            self.save_state()
            print(f"submitted batch {bid}: {len(chunk)} prompts")
            room -= 1
            n_new += 1
        return n_new

    def _create(self, chunk, cids):
        if self.provider == "openai":
            d = os.path.join(self.args.outdir, "batch_inputs")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{self.name}_{time.strftime('%Y%m%d_%H%M%S')}_{len(chunk)}.jsonl")
            with open(path, "w") as f:
                for p, cid in zip(chunk, cids):
                    f.write(json.dumps(dict(custom_id=cid, method="POST", url="/v1/chat/completions",
                                            body=self.body(p)), ensure_ascii=False) + "\n")
            fobj = self.client.files.create(file=open(path, "rb"), purpose="batch")
            b = self.client.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions",
                                           completion_window="24h",
                                           metadata={"project": "chores-llm", "model": self.name})
            return b.id
        reqs = [dict(custom_id=cid, params=self.body(p)) for p, cid in zip(chunk, cids)]
        return self.client.messages.batches.create(requests=reqs).id

    def refresh(self):
        """Update status of open batches; returns the ones that are finished and not yet collected."""
        ready = []
        for b in self.open_batches():
            if self.provider == "openai":
                r = self.client.batches.retrieve(b["id"])
                b["status"] = r.status
                rc = r.request_counts
                b["counts"] = dict(total=rc.total, completed=rc.completed, failed=rc.failed) if rc else None
                b["output_file_id"], b["error_file_id"] = r.output_file_id, r.error_file_id
                if r.status == "failed" and r.errors:
                    b["errors"] = [getattr(e, "message", str(e)) for e in (r.errors.data or [])][:3]
                if r.status in ("completed", "failed", "expired", "cancelled"):
                    ready.append(b)
            else:
                r = self.client.messages.batches.retrieve(b["id"])
                b["status"] = r.processing_status
                rc = r.request_counts
                b["counts"] = dict(processing=rc.processing, succeeded=rc.succeeded, errored=rc.errored,
                                   canceled=rc.canceled, expired=rc.expired)
                if r.processing_status == "ended":
                    ready.append(b)
        self.save_state()
        return ready

    def collect_one(self, b):
        recs, failed = [], {}
        done = load_done(self.out_path)
        if self.provider == "openai":
            for fid in (b.get("output_file_id"), b.get("error_file_id")):
                if not fid:
                    continue
                for line in self.client.files.content(fid).text.splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    cid, p = row["custom_id"], self.by_cid.get(row["custom_id"])
                    resp = row.get("response") or {}
                    if p and resp.get("status_code") == 200 and p["prompt_id"] not in done:
                        recs.append(self.parse_openai(p, resp["body"], "batch", b["id"]))
                    elif p and p["prompt_id"] not in done:
                        failed[cid] = (row.get("error") or resp.get("body", {}).get("error") or {}).get("message")
        else:
            for e in self.client.messages.batches.results(b["id"]):
                p = self.by_cid.get(e.custom_id)
                if not p or p["prompt_id"] in done:
                    continue
                if e.result.type == "succeeded":
                    recs.append(self.parse_anthropic(p, e.result.message, "batch", b["id"]))
                else:
                    err = getattr(e.result, "error", None)
                    failed[e.custom_id] = f"{e.result.type}: {err}" if err else e.result.type
        self.append(recs)
        got = {custom_id(r["prompt_id"]) for r in recs}
        whole_batch_failed = b["status"] == "failed"  # e.g. queue limit hit: not the prompts' fault
        for cid in b["custom_ids"]:  # anything without an answer (failed, expired, missing) is retried later
            if not whole_batch_failed and cid not in got and self.by_cid[cid]["prompt_id"] not in done:
                self.state["tries"][cid] = self.state["tries"].get(cid, 0) + 1
        b["collected"], b["n_ok"], b["n_failed"] = True, len(recs), len(b["custom_ids"]) - len(recs)
        b["custom_ids"] = []  # keep the state file small once collected
        if failed:
            b["example_errors"] = list(dict.fromkeys(failed.values()))[:3]
        self.save_state()
        print(f"collected {b['id']} ({b['status']}): {len(recs)} answers, {b['n_failed']} to retry"
              + (f" | e.g. {b['example_errors'][0]}" if failed else ""))

    def collect(self):
        for b in self.refresh():
            self.collect_one(b)

    def status(self):
        self.refresh()
        done = load_done(self.out_path)
        sel = select(self.prompts, self.args.sample)
        n_done = sum(p["prompt_id"] in done for p in sel)
        todo, gave_up = self.pending()
        print(f"{self.name} ({self.cfg['model_id']}): {n_done}/{len(sel)} answered, "
              f"{len(self.in_flight())} in flight, {len(todo)} not yet submitted, {gave_up} given up")
        for b in self.state["batches"][-10:]:
            print(f"  {b['id']}  {b['status']:<11} n={b['n']:<6} submitted {b['submitted']}  "
                  f"{'collected' if b.get('collected') else ''} {b.get('counts') or ''} {b.get('errors') or ''}")

    def run(self):
        self.write_meta("batch")
        while True:
            self.collect()
            self.submit()
            todo, _ = self.pending()
            if not self.open_batches() and not todo:
                break
            self.status()
            print(f"[{now()}] waiting {self.args.poll}s ...", flush=True)
            time.sleep(self.args.poll)
        self.status()
        print("all done")


def get_client(provider):
    if provider == "openai":
        from openai import OpenAI
        return OpenAI()
    import anthropic
    return anthropic.Anthropic()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["smoke", "realtime", "run", "submit", "status", "collect"])
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--model-id", default=None, help="override the API model string")
    ap.add_argument("--prompts", default=PROMPTS)
    ap.add_argument("--outdir", default=None, help="default: results/<model>")
    ap.add_argument("--sample", action="store_true", help="only the 240-prompt sample (same as run.py)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts not yet done")
    ap.add_argument("--n", type=int, default=20, help="prompts for smoke")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-active", type=int, default=None,
                    help="batches in flight at once (more = faster, but OpenAI caps queued tokens per tier)")
    ap.add_argument("--poll", type=int, default=120, help="seconds between status checks in run")
    ap.add_argument("--send-seed", action="store_true", help="also send the seed to OpenAI")
    ap.add_argument("--workers", type=int, default=32, help="requests at once for realtime")
    args = ap.parse_args(argv)
    r = Run(args)
    if args.cmd == "submit":
        r.write_meta("batch")
        r.submit(max_new=10 ** 6)
    else:
        getattr(r, args.cmd)()


if __name__ == "__main__":
    sys.exit(main())
