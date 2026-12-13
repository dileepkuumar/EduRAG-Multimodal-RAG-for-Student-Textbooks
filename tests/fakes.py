"""
Test doubles so the whole pipeline runs WITHOUT API credentials.

* FakeVisionModel returns scripted figure descriptions / OCR JSON. It stands in
  for Gemini vision; the scripted text mirrors what is drawn in the synthetic
  fixture PDF (tests/fixtures/make_pdfs.py).
* ExtractiveFakeLLM is a deterministic "answerer": it reads the SOURCES in the
  prompt, picks the source that shares the most keywords with the question and
  quotes its best sentence with that source's ID. If nothing overlaps it answers
  [NO_EVIDENCE]. It does not test answer quality, only that the plumbing
  (retrieval -> prompt -> citations) works.

These fakes are only used by tests. The application itself always uses Gemini.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

STOP = {"what", "which", "where", "when", "does", "about", "there", "their", "these", "those",
        "textbook", "according", "explain", "please", "shown", "figure", "table", "called",
        "between", "value", "label", "labelled", "would", "could", "should"}


def _text_of(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return str(content)


def count_images(message: BaseMessage) -> int:
    content = message.content
    if not isinstance(content, list):
        return 0
    return sum(1 for c in content if isinstance(c, dict) and c.get("type") == "image_url")


class CallableChatModel(BaseChatModel):
    """Chat model whose reply is produced by a Python function (for tests)."""

    responder: Callable[[list[BaseMessage]], str]
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "fake-callable"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        reply = self.responder(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


# --------------------------------------------------------------------------
# Vision fake: scripted outputs matching the synthetic fixture drawings
# --------------------------------------------------------------------------

def fake_vision_responder(messages: list[BaseMessage]) -> str:
    system = _text_of(messages[0])
    human = _text_of(messages[-1])
    if "transcribe" in system.lower():
        return json.dumps({
            "text": "1.4 The quorn valve. The quorn valve is a tiny gate in the stem of a test "
                    "plant. It opens at sunrise and closes at sunset to control water flow.",
            "visual_description": "",
            "unreadable": False,
        })
    if "Printed caption: Figure 1.1" in human:
        return ("Labelled line diagram of a test plant inside a rectangular frame. Labels: Root "
                "(bottom), Stem (vertical green line), Leaf (green oval, upper right) and Trevel "
                "(pink circular bud where the leaf joins the stem). The Trevel sits at the top of the stem.")
    return "Photograph-style picture of green hills under a blue sky with a yellow sun."


def make_vision_model() -> CallableChatModel:
    return CallableChatModel(responder=fake_vision_responder, calls=[])


# --------------------------------------------------------------------------
# Answer fake: extractive, keyword overlap, cites the source it used
# --------------------------------------------------------------------------

SOURCE_RE = re.compile(r'<source id="(S\d+)"[^>]*>\n(.*?)\n</source>', re.DOTALL)
COMPUTED_RE = re.compile(r'<computed id="(C\d+)"[^>]*>(.*?)</computed>', re.DOTALL)


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in STOP}


def extractive_responder(messages: list[BaseMessage]) -> str:
    human = _text_of(messages[-1])
    question = human.split("QUESTION:", 1)[-1].split("\n", 1)[0]
    q_words = _keywords(question)
    computed = COMPUTED_RE.findall(human)
    if computed:
        cid, fact = computed[0]
        return f"{fact.strip()} [{cid}]"
    best, best_score = None, 0
    for sid, body in SOURCE_RE.findall(human):
        score = len(q_words & _keywords(body))
        if score > best_score:
            best, best_score = (sid, body), score
    if best is None:
        return "[NO_EVIDENCE] The selected textbook does not cover this question."
    sid, body = best
    sentences = re.split(r"(?<=[.!?])\s+", body.replace("\n", " "))
    sentence = max(sentences, key=lambda s: len(q_words & _keywords(s)))
    return f"{sentence.strip()} [{sid}]"


def make_answer_model() -> CallableChatModel:
    return CallableChatModel(responder=extractive_responder, calls=[])
