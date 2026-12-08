#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Record OpenJev HTTP request/response fixtures for Jev Bush's serving layer.

Runs the real OpenJev application (a pinned checkout) in process, with its model
engine replaced by a deterministic stub, and records each request and the exact
response OpenJev gives. The fixtures are compatibility tests for Jev Bush's C
reimplementation of the OpenJev HTTP API: routing, validation, auth, body limits,
error shapes and the /v1/decisions translation. They say nothing about model
probabilities; the stub's answers are a fixed rule the C side reproduces.

Usage:
    python3 tools/record_openjev_fixtures.py --openjev PATH/TO/openjev \
        --output test/fixtures/openjev/fixtures.json

Requirements: Python 3.10+ with fastapi, pydantic, starlette and httpx (what
OpenJev's API module imports). No model, tokenizer or network access is used.

Stubbing (kept minimal):
- ``openjev.api.Engine`` is replaced by ``StubEngine`` (below), so the app's
  lifespan builds no model client. The tokenizer passed to ``create_app`` is a
  dummy object, so ``transformers`` is never imported.
- Nothing is stubbed in ``sys.modules``: at the pinned commit ``openjev.api``
  imports only fastapi, pydantic, starlette, httpx and OpenJev's own modules.
- The chat ``Generator`` and ``QueueLog`` are OpenJev's own; constructing them
  opens no connection.

Response values that vary per run (request ids, server-timing durations) are not
recorded; only the names of the headers present are. The output is written with
sorted keys and is byte-identical across runs with the same library versions.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path

PINNED_COMMIT = "779a8040f4591382cf61472078d14015479c7b37"
PINNED_VERSION = "1.1.0"
REPOSITORY = "https://github.com/razorback16/openjev"

STUB_DESCRIPTION = (
    "The model engine is replaced by a stub whose decide(questions, state, seed, images, options) "
    "returns (answers, 42, 0), so usage is input_tokens 42 and output_tokens 0. Questions are "
    "answered in request order. noul: {type: noul, noul: 0.7}. choice with criteria keys k_1..k_n "
    "(request order): n == 1 gives {type: choice, choice: k_1, probabilities: {k_1: 1.0}, "
    "confidence: 1.0}; otherwise probabilities {k_1: 0.7, k_i: 0.3/(n-1) for i > 1}, choice k_1, "
    "confidence 0.5. score with n criteria levels: n == 1 gives {type: score, score: 0.0, legend: "
    "{\"0\": criteria[0]}, probabilities: {\"0\": 1.0}, confidence: 1.0}; otherwise p_0 = 0.7, "
    "p_i = 0.3/(n-1) for i > 0, score = sum(i*p_i) accumulated left to right over i = 0..n-1 in "
    "IEEE double precision starting from integer 0, legend {str(i): criteria[i]}, probabilities "
    "{str(i): p_i}, confidence 0.5. Key order inside each answer is as listed (type first). "
    "A state equal to \"__overloaded__\" raises openjev.engine.Overloaded(\"OpenJev is at "
    "capacity. Retry shortly.\"); a state equal to \"__unavailable__\" raises "
    "httpx.ConnectError(\"down\"). Seed, images and options are ignored."
)

# Response headers whose values are recorded; every other header is recorded by name only.
VALUE_HEADERS = ("content-type", "retry-after")
# Headers not recorded at all (transport details that differ between servers).
IGNORED_HEADERS = {"date", "server", "content-length"}


def checkout_head(path):
    """The commit the checkout's HEAD names, read with git or, failing that, from .git."""
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    git = path / ".git"
    head = (git / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    if (git / ref).is_file():
        return (git / ref).read_text().strip()
    packed = git / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    raise SystemExit(f"cannot resolve HEAD of {path}")


def stub_answer(q):
    """The stub's answer for one question (see STUB_DESCRIPTION)."""
    if q["type"] == "noul":
        return {"type": "noul", "noul": 0.7}
    if q["type"] == "choice":
        keys = list(q["criteria"])
        n = len(keys)
        if n == 1:
            return {"type": "choice", "choice": keys[0], "probabilities": {keys[0]: 1.0}, "confidence": 1.0}
        probs = {keys[0]: 0.7}
        for k in keys[1:]:
            probs[k] = 0.3 / (n - 1)
        return {"type": "choice", "choice": keys[0], "probabilities": probs, "confidence": 0.5}
    criteria = q["criteria"]
    n = len(criteria)
    if n == 1:
        return {"type": "score", "score": 0.0, "legend": {"0": criteria[0]}, "probabilities": {"0": 1.0},
                "confidence": 1.0}
    p = [0.7] + [0.3 / (n - 1)] * (n - 1)
    score = 0
    for i in range(n):
        score += i * p[i]
    return {"type": "score", "score": score, "legend": {str(i): criteria[i] for i in range(n)},
            "probabilities": {str(i): p[i] for i in range(n)}, "confidence": 0.5}


def make_stub_engine(engine_module, priority_module, httpx):
    class StubEngine:
        """Stands in for openjev.engine.Engine: what the lifespan, /health and answer() touch."""

        def __init__(self, settings, tokenizer):
            self.settings = settings
            self.admission = priority_module.Admission()
            # no ``engine`` attribute: /health reads getattr(engine, "engine", None) and reports ok

        async def decide(self, questions, state, seed, images, options):
            if state == "__overloaded__":
                raise engine_module.Overloaded("OpenJev is at capacity. Retry shortly.")
            if state == "__unavailable__":
                raise httpx.ConnectError("down")
            return {qid: stub_answer(q) for qid, q in questions.items()}, 42, 0

        async def close(self):
            pass

    return StubEngine


EXAMPLE = {  # Jev's quickstart request, as in OpenJev's tests/test_api.py
    "state": "Hi, I've been trying to connect my Stripe account but keep getting a 403 error.",
    "model": "jev-latest",
    "questions": {
        "department": {"type": "choice", "instructions": "Which team should handle this",
                       "criteria": {"billing": "Payment or subscription issues",
                                    "technical": "Bugs or integration problems",
                                    "sales": "Pricing or account questions"}},
        "frustration": {"type": "score", "instructions": "How frustrated the customer appears",
                        "criteria": ["Calm, just stating facts", "Frustrated but civil", "Very angry, strong language"]},
        "is_urgent": {"type": "noul", "instructions": "The message conveys urgency or time-sensitivity"},
    },
}

DECISION = {
    "model": "jev-latest",
    "input": "Hi, I've been trying to connect my Stripe account but keep getting a 403 error.",
    "questions": [
        {"type": "predicate", "name": "is_urgent",
         "instructions": "The message conveys urgency or time-sensitivity"},
        {"type": "choice", "name": "department", "instructions": "Which team should handle this",
         "choices": [{"value": "billing", "description": "Payment or subscription issues"},
                     {"value": "technical", "description": "Bugs or integration problems"},
                     {"value": "sales", "description": "Pricing or account questions"}]},
        {"type": "score", "name": "frustration", "instructions": "How frustrated the customer appears",
         "levels": [{"label": "calm", "description": "Calm, just stating facts"},
                    {"label": "frustrated", "description": "Frustrated but civil"},
                    {"label": "angry", "description": "Very angry, strong language"}]},
    ],
}


def example(**changes):
    body = json.loads(json.dumps(EXAMPLE))
    body.update(changes)
    return body


def decision(**changes):
    body = json.loads(json.dumps(DECISION))
    body.update(changes)
    return body


def without(body, key):
    body = json.loads(json.dumps(body))
    del body[key]
    return body


JSON_HEADERS = {"content-type": "application/json"}
KEY = {"api_key": "test-key"}


def case(name, method, path, json_body=None, raw=None, headers=None, settings=None):
    request = {"method": method, "path": path, "headers": dict(headers or {})}
    if json_body is not None:
        request["json"] = json_body
        request["headers"] = {**JSON_HEADERS, **request["headers"]}
    elif raw is not None:
        request["raw"] = raw
        request["headers"] = {**JSON_HEADERS, **request["headers"]}
    return {"name": name, "settings": dict(settings or {}), "request": request}


def cases():
    sys1 = "/v1/systemone"
    dec = "/v1/decisions"
    out = [
        case("systemone_example", "POST", sys1, example()),
        case("systemone_object_state", "POST", sys1,
             example(state={"customer": "Ana", "message": "Stripe keeps returning 403", "tier": "pro"})),
        case("systemone_single_option_and_level", "POST", sys1, example(questions={
            "only": {"type": "choice", "criteria": {"yes": "The only option"}},
            "level": {"type": "score", "criteria": ["The only level"]},
        })),
        case("systemone_samples_4", "POST", sys1, example(samples=4)),
        case("systemone_model_openjev_latest", "POST", sys1, example(model="openjev-latest")),
        case("systemone_model_diffusiongemma_26b", "POST", sys1, example(model="diffusiongemma-26b")),
        case("systemone_model_openjev_0_1", "POST", sys1, example(model="openjev-0.1")),
        case("systemone_model_jev_preview", "POST", sys1, example(model="jev-preview")),
        case("systemone_unknown_model", "POST", sys1, example(model="nope")),
        case("systemone_missing_questions", "POST", sys1, without(EXAMPLE, "questions")),
        case("systemone_empty_questions", "POST", sys1, example(questions={})),
        case("systemone_unknown_question_type", "POST", sys1,
             example(questions={"order": {"type": "rank", "criteria": ["a", "b"]}})),
        case("systemone_choice_without_criteria", "POST", sys1,
             example(questions={"pick": {"type": "choice", "instructions": "Pick one"}})),
        case("systemone_score_empty_criteria", "POST", sys1,
             example(questions={"rate": {"type": "score", "criteria": []}})),
        case("systemone_samples_0", "POST", sys1, example(samples=0)),
        case("systemone_samples_33", "POST", sys1, example(samples=33)),
        case("systemone_steps_0", "POST", sys1, example(steps=0)),
        case("systemone_steps_9", "POST", sys1, example(steps=9)),
        case("systemone_think_negative", "POST", sys1, example(think=-1)),
        case("systemone_state_number", "POST", sys1, example(state=5)),
        case("systemone_model_number", "POST", sys1, example(model=5)),
        case("systemone_malformed_json", "POST", sys1, raw="{"),
        case("systemone_body_array", "POST", sys1, []),
        case("systemone_too_many_questions", "POST", sys1, example(questions={
            "a": {"type": "noul"}, "b": {"type": "noul"}, "c": {"type": "noul"}}),
            settings={"max_questions": 2}),
        case("systemone_overloaded", "POST", sys1, example(state="__overloaded__")),
        case("systemone_unavailable", "POST", sys1, example(state="__unavailable__")),
        case("systemone_auth_missing", "POST", sys1, example(), settings=KEY),
        case("systemone_auth_wrong", "POST", sys1, example(), headers={"authorization": "Bearer wrong"},
             settings=KEY),
        case("systemone_auth_ok", "POST", sys1, example(), headers={"authorization": "Bearer test-key"},
             settings=KEY),
        case("models_auth_missing", "GET", "/v1/models", settings=KEY),
        case("models_auth_ok", "GET", "/v1/models", headers={"authorization": "Bearer test-key"}, settings=KEY),
        case("health_auth_missing", "GET", "/health", settings=KEY),
        case("systemone_body_too_large", "POST", sys1, example(state="x" * 1024),
             settings={"max_body_bytes": 256}),
        case("decisions_named", "POST", dec, decision()),
        case("decisions_unnamed", "POST", dec,
             decision(questions=[{k: v for k, v in q.items() if k != "name"} for q in DECISION["questions"]])),
        case("decisions_message_input", "POST", dec, decision(input=[
            {"role": "user", "content": [{"type": "input_text", "text": "Hi, my Stripe connection fails."},
                                         {"type": "input_text", "text": "It returns 403 every time."}]},
            {"type": "message", "role": "user", "content": "Please help soon."},
        ])),
        case("decisions_boolean_collision", "POST", dec, decision(questions=[
            {"type": "choice", "name": "flag",
             "choices": [{"value": True}, {"value": "true", "description": "The text true"}, {"value": False}]},
        ])),
        case("decisions_duplicate_choice_values", "POST", dec, decision(questions=[
            {"type": "choice", "name": "dup", "choices": [{"value": "a"}, {"value": "a"}]},
        ])),
        case("decisions_duplicate_names", "POST", dec, decision(questions=[
            {"type": "predicate", "name": "same"}, {"type": "predicate", "name": "same"},
        ])),
        case("decisions_assistant_role", "POST", dec, decision(input=[
            {"role": "assistant", "content": "I can help with that."},
        ])),
        case("decisions_empty_questions", "POST", dec, decision(questions=[])),
        case("decisions_unknown_model", "POST", dec, decision(model="nope")),
        case("decisions_overloaded", "POST", dec, decision(input="__overloaded__")),
        case("decisions_hosted_image", "POST", dec, decision(input=[
            {"role": "user", "content": [{"type": "input_text", "text": "What is in this picture?"},
                                         {"type": "input_image", "image_url": "https://example.com/cat.png"}]},
        ])),
        case("decisions_auth_missing", "POST", dec, decision(), settings=KEY),
        case("decisions_auth_wrong", "POST", dec, decision(), headers={"authorization": "Bearer wrong"},
             settings=KEY),
        case("decisions_malformed_json", "POST", dec, raw="{"),
        case("models", "GET", "/v1/models"),
        case("health", "GET", "/health"),
        case("not_found", "GET", "/nope"),
    ]
    names = [c["name"] for c in out]
    assert len(names) == len(set(names)), "case names must be unique"
    return out


def record_response(r):
    response = {"status": r.status_code}
    headers = {k: r.headers[k] for k in VALUE_HEADERS if k in r.headers}
    response["headers"] = headers
    response["header_names"] = sorted({k.lower() for k in r.headers.keys()} - IGNORED_HEADERS)
    try:
        response["json"] = json.loads(r.content)
    except ValueError:
        response["text"] = r.content.decode("utf-8", "replace")
    return response


def run(openjev_path):
    # Settings read OPENJEV_* from the environment; leave only the defaults.
    for name in [n for n in os.environ if n.startswith("OPENJEV_")]:
        del os.environ[name]
    sys.path.insert(0, str(openjev_path))
    # OpenJev logs each rejected request; the fixtures record the responses instead
    logging.getLogger("openjev").disabled = True
    # Starlette's notice that its TestClient prefers httpx2 changes nothing recorded here
    warnings.filterwarnings("ignore", message=".*httpx.*")
    import fastapi
    import httpx
    import pydantic
    import starlette
    from fastapi.testclient import TestClient

    import openjev
    import openjev.api as api
    import openjev.engine as engine_module
    import openjev.priority as priority_module
    from openjev.config import Settings

    if openjev.__version__ != PINNED_VERSION:
        raise SystemExit(f"OpenJev version {openjev.__version__}, expected {PINNED_VERSION}")
    api.Engine = make_stub_engine(engine_module, priority_module, httpx)
    tokenizer = object()  # never used: the stub engine takes the place of the one that would

    recorded = []
    for c in cases():
        app = api.create_app(Settings(**c["settings"]), tokenizer=tokenizer)
        req = c["request"]
        with TestClient(app, raise_server_exceptions=True) as client:
            kwargs = {"headers": req["headers"]}
            if "json" in req:
                kwargs["content"] = json.dumps(req["json"]).encode()
            elif "raw" in req:
                kwargs["content"] = req["raw"].encode()
            r = client.request(req["method"], req["path"], **kwargs)
        recorded.append({**c, "response": record_response(r)})

    return {
        "openjev": {"repository": REPOSITORY, "commit": PINNED_COMMIT, "version": PINNED_VERSION},
        # 422 bodies are FastAPI/pydantic's own words and links; they follow these versions
        "environment": {"python": f"{sys.version_info.major}.{sys.version_info.minor}",
                        "fastapi": fastapi.__version__, "pydantic": pydantic.VERSION,
                        "starlette": starlette.__version__, "httpx": httpx.__version__},
        "stub": STUB_DESCRIPTION,
        "cases": recorded,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--openjev", required=True, type=Path, help="OpenJev checkout at the pinned commit")
    ap.add_argument("--output", required=True, type=Path, help="fixture JSON to write")
    args = ap.parse_args()
    path = args.openjev.resolve()
    head = checkout_head(path)
    if head != PINNED_COMMIT:
        raise SystemExit(f"{path} is at {head}, not the pinned OpenJev commit {PINNED_COMMIT}")
    data = run(path)
    text = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {len(data['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
