"""Reuse recorded Flash responses only for an exact request in the same question."""

from .freeze import require, digest
from .meter import Meter, read, save, MODEL
from models.retriever import mixture_of_graph_question_answer_pipeline as qa


def evidence_prompt(content, phase):
    if phase not in ("sub_answer", "final"):
        return content
    base = qa.CHAIN_REASONING_HEAD
    fallback = ("3. If the context is not relevant or insufficient, use your own knowledge "
                "to provide the best possible answer\n")
    suffix = " If the context is not relevant, answer based on your knowledge."
    require(base.count(fallback) == 1 and base in content, "Unexpected prompt")
    head = base.replace(fallback, "").replace("\n4. ", "\n3. ").replace("\n5. ", "\n4. ")
    if phase == "final":
        first, _, last = content.rpartition(base)
        return first + head + last
    require(content.startswith(base) and content.endswith(suffix), "Unexpected sub-answer prompt")
    return head + content[len(base):-len(suffix)]


class PairedMeter(Meter):
    def __init__(self, client, qid, prior):
        super().__init__(client, qid)
        self.mode = None
        self.prior = prior

    def call_api(self, content, *, thinking=False):
        if self.mode == "evidence_only":
            content = evidence_prompt(content, self.phase)
        return super().call_api(content, thinking=thinking)

    def fetch(self, body, stage, ordinal, key, path):
        if self.prior:
            subdir = {"plain": "final_thinking" if self.qid.startswith("musique_") else
                      "final_thinking_transfer", "evidence_only": "evidence_only"}.get(self.mode, "")
            old_path = self.prior / subdir / "calls" / self.qid / path.name
            if old_path.is_file():
                prior = read(old_path)
                require(prior["prompt"] == body["messages"][0]["content"] and prior["key"] == key
                        and prior["stage"] == stage and prior["ordinal"] == ordinal
                        and prior["model"] == MODEL and prior["qid"] == self.qid
                        and prior["finish"] == "stop" and prior["output"], "Prior call mismatch")
                record = dict(prior, reused_from=str(old_path.relative_to(self.prior)),
                              source_sha256=digest(old_path.read_bytes()))
                save(path, record)
                return record
            if stage in ("decompose", "sub_answer"):
                raise ValueError(f"Unexpected prefix change in {self.qid} at {stage} {ordinal}")
        return super().fetch(body, stage, ordinal, key, path)
