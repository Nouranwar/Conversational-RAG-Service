"""Score the RAG answers of a project against a golden dataset (a JSON file).

Run from the src folder, with the server stopped (local Qdrant locks its folder):

    python -m evaluation.run --project-id my_project
    python -m evaluation.run --project-id my_project --dataset other.json --limit 5

The golden dataset is EVAL_GOLDEN_DATASET (a .json file, or a folder holding exactly one):
    {"qa_pairs": [{"id": 1, "question": "...", "answer": "..."}, ...]}   (a bare list works too)
The project's documents must already be uploaded, processed and indexed.
"""

import argparse
import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path

from controllers.GenerationController import GenerationController
from evaluation.metrics import BERTScoreMetric, CosineSimilarityMetric
from helpers.config import get_settings
from helpers.logging_config import setup_logging
from stores.llm.LLMFactory import LLMFactory
from stores.vectordb.VectorDBPFactory import VectorDBPFactory

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("evaluation_reports")
# the references have no "[1]" citation markers, so they are removed from the answer
CITATIONS = re.compile(r"(?:\s*\[\d+\])+")


def load_golden(location):
    path = Path(location)
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if len(files) != 1:
            raise SystemExit(f"{path} must hold exactly one .json file (found {len(files)})")
        path = files[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = data["qa_pairs"] if isinstance(data, dict) else data
    for n, pair in enumerate(pairs, start=1):
        if not str(pair.get("question", "")).strip() or not str(pair.get("answer", "")).strip():
            raise SystemExit(f"{path.name}: row {pair.get('id', n)} needs a question and an answer")
    return path, pairs


def build_clients(settings):
    """The same clients main.py builds at startup."""
    factory = LLMFactory(config=settings)
    generation = factory.create(provider=settings.GENERATION_BACKEND)
    embedding = (
        generation
        if settings.GENERATION_BACKEND == settings.EMBEDDING_BACKEND
        else factory.create(provider=settings.EMBEDDING_BACKEND)
    )
    generation.set_generation_model(model_id=settings.GENERATION_MODEL_ID)
    embedding.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID, embedding_size=settings.EMBEDDING_MODEL_SIZE
    )
    vectordb = VectorDBPFactory(settings).create(provider=settings.VECTOR_DB_BACKEND)
    vectordb.connect()
    return generation, embedding, vectordb


def evaluate(pairs, answer_fn, metrics):
    """A question that fails (no answer, or any metric error) is marked "failed" and left out
    of every average, so all metrics are averaged over the same questions and a failure is
    never counted as a score of 0."""
    items = []
    for n, pair in enumerate(pairs, start=1):
        item = {"id": pair.get("id", n), "question": pair["question"], "reference": pair["answer"]}
        try:
            answer, _ = answer_fn(pair["question"])
            if not answer:  # the cause was logged where it happened
                raise RuntimeError("no answer generated")
            item["generated"] = answer
            item["scores"] = {}
            for metric in metrics:
                item["scores"].update(
                    metric.compute(pair["answer"], CITATIONS.sub("", answer).strip())
                )
            item["status"] = "ok"
        except Exception as exc:
            logger.warning("Question %s failed: %s", item["id"], exc)
            item.update(status="failed", error=str(exc))
        items.append(item)
        scores = " ".join(f"{k}={v:.3f}" for k, v in item.get("scores", {}).items())
        print(f"[{n}/{len(pairs)}] id={item['id']} {item['status']} {scores}".rstrip(), flush=True)
    return items


def summarize(items):
    ok = [i for i in items if i["status"] == "ok"]
    metrics = {}
    for name in sorted({k for i in ok for k in i["scores"]}):
        values = [i["scores"][name] for i in ok]
        metrics[name] = {
            "mean": round(sum(values) / len(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        }
    return {"questions": len(items), "answered": len(ok), "failed": len(items) - len(ok), "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--dataset", help="golden dataset .json file or folder (default: EVAL_GOLDEN_DATASET)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.LOG_LEVEL)
    dataset_path, pairs = load_golden(args.dataset or settings.EVAL_GOLDEN_DATASET)
    if args.limit:
        pairs = pairs[: args.limit]

    generation, embedding, vectordb = build_clients(settings)
    try:
        controller = GenerationController(
            generation_client=generation, embedding_client=embedding, vectordb_client=vectordb
        )
        metrics = [
            CosineSimilarityMetric(embedding),
            BERTScoreMetric(model_type=settings.EVAL_BERTSCORE_MODEL_TYPE or None),
        ]
        for metric in metrics:
            metric.warmup()  # loads the BERTScore model once, before the loop
        logger.info("Evaluating project %s: %s questions from %s", args.project_id, len(pairs), dataset_path.name)
        items = evaluate(
            pairs,
            lambda question: controller.answer(args.project_id, question, settings.RETRIEVAL_TOP_K),
            metrics,
        )
    finally:
        vectordb.disconnect()

    summary = summarize(items)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_id": args.project_id,
        "dataset": {"path": str(dataset_path), "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:12]},
        "top_k": settings.RETRIEVAL_TOP_K,
        "generation_model": settings.GENERATION_MODEL_ID,
        "embedding_model": settings.EMBEDDING_MODEL_ID,
        "summary": summary,
        "items": items,
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / f"eval_{args.project_id}_{datetime.now():%Y%m%d_%H%M%S}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nQuestions: {summary['questions']}  answered: {summary['answered']}  failed: {summary['failed']}")
    print(f"{'metric':<24}{'mean':>8}{'min':>8}{'max':>8}")
    for name, m in summary["metrics"].items():
        print(f"{name:<24}{m['mean']:>8.4f}{m['min']:>8.4f}{m['max']:>8.4f}")
    print(f"\nFull report: {report_path}")


if __name__ == "__main__":
    main()
