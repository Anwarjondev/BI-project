from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_GLOB = "runs/count/**/vehicle_counts.db"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


@dataclass
class CountSnapshot:
    label: str
    value: int


def find_latest_database_path() -> Path | None:
    databases = sorted(
        PROJECT_ROOT.glob(DEFAULT_DB_GLOB),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return databases[0] if databases else None


def resolve_database_path(db_path: str | None) -> Path | None:
    if db_path:
        path = Path(db_path)
        if path.exists():
            return path
        return None
    return find_latest_database_path()


def _normalize_question(question: str) -> str:
    return question.strip().lower()


def _date_clause_for_question(question: str) -> tuple[str | None, tuple[Any, ...], str | None]:
    normalized = _normalize_question(question)

    if "yesterday" in normalized:
        return "date(created_at) = date('now', '-1 day')", (), "yesterday"
    if "today" in normalized:
        return "date(created_at) = date('now')", (), "today"
    if "this week" in normalized:
        return "date(created_at) >= date('now', 'weekday 1', '-7 days')", (), "this week"
    if "last 7 days" in normalized or "past 7 days" in normalized:
        return "date(created_at) >= date('now', '-7 days')", (), "last 7 days"

    explicit_date = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", question)
    if explicit_date:
        return "date(created_at) = date(?)", (explicit_date.group(1),), explicit_date.group(1)

    return None, (), None


def _matches_source_filter(question: str, source: str | None) -> bool:
    if not source:
        return True

    normalized = _normalize_question(question)
    source_name = Path(source).name.lower()
    return source_name in normalized or source.lower() in normalized


def _load_run_summaries(db_path: Path, date_clause: str | None, date_params: tuple[Any, ...]) -> list[dict[str, Any]]:
    query = [
        "SELECT run_name, source, counting_approach, total_count, count_per_class_json, created_at",
        "FROM run_summaries",
    ]
    params: list[Any] = []

    if date_clause:
        query.append(f"WHERE {date_clause}")
        params.extend(date_params)

    query.append("ORDER BY datetime(created_at) DESC, id DESC")

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("\n".join(query), params).fetchall()
        return [dict(row) for row in rows]


def _load_observation_counts(db_path: Path, date_clause: str | None, date_params: tuple[Any, ...]) -> dict[str, Any]:
    query = [
        "SELECT COUNT(*) AS observation_count, COUNT(DISTINCT vehicle_id) AS unique_vehicle_count",
        "FROM vehicle_observations",
    ]
    params: list[Any] = []

    if date_clause:
        query.append(f"WHERE {date_clause}")
        params.extend(date_params)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute("\n".join(query), params).fetchone()
        return dict(row) if row is not None else {"observation_count": 0, "unique_vehicle_count": 0}


def _aggregate_class_counts_from_observations(db_path: Path, date_clause: str | None, date_params: tuple[Any, ...]) -> dict[str, int]:
    query = [
        "SELECT vehicle_type, COUNT(*) AS cnt",
        "FROM vehicle_observations",
    ]
    params: list[Any] = []

    if date_clause:
        query.append(f"WHERE {date_clause}")
        params.extend(date_params)

    query.append("GROUP BY vehicle_type")

    totals: dict[str, int] = {}
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute("\n".join(query), params).fetchall()
        for row in rows:
            vehicle_type = row[0]
            cnt = int(row[1])
            totals[str(vehicle_type)] = cnt

    return dict(sorted(totals.items(), key=lambda item: item[0]))


def _aggregate_class_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    totals: defaultdict[str, int] = defaultdict(int)

    for row in rows:
        raw_counts = row.get("count_per_class_json")
        if not raw_counts:
            continue
        try:
            class_counts = json.loads(raw_counts)
        except json.JSONDecodeError:
            continue
        for label, value in class_counts.items():
            totals[str(label)] += int(value)

    return dict(sorted(totals.items(), key=lambda item: item[0]))


def _latest_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    return rows[0] if rows else None


def build_answer_context(question: str, db_path: Path) -> dict[str, Any]:
    date_clause, date_params, date_label = _date_clause_for_question(question)
    summary_rows = _load_run_summaries(db_path, date_clause, date_params)

    if summary_rows and not _matches_source_filter(question, summary_rows[0].get("source")):
        summary_rows = [row for row in summary_rows if _matches_source_filter(question, row.get("source"))]

    aggregated_total = sum(int(row["total_count"]) for row in summary_rows)
    class_totals = _aggregate_class_counts(summary_rows)
    latest_summary = _latest_summary(summary_rows)

    observation_totals = _load_observation_counts(db_path, date_clause, date_params)

    # If run_summaries did not contain per-class totals, try aggregating from raw observations
    if not class_totals:
        obs_class_totals = _aggregate_class_counts_from_observations(db_path, date_clause, date_params)
        if obs_class_totals:
            class_totals = obs_class_totals

    return {
        "question": question,
        "date_label": date_label,
        "database": str(db_path),
        "summary_count": len(summary_rows),
        "total_count": aggregated_total,
        "class_totals": class_totals,
        "latest_summary": latest_summary,
        "observation_totals": observation_totals,
    }


def _build_plain_answer(context: dict[str, Any]) -> str:
    date_label = context.get("date_label")
    total_count = context.get("total_count", 0)
    class_totals = context.get("class_totals", {})
    latest_summary = context.get("latest_summary")
    summary_count = context.get("summary_count", 0)
    observation_totals = context.get("observation_totals", {})

    # Quick path: if user asks specifically about vehicle types, return a concise breakdown
    normalized_q = _normalize_question(context.get("question", ""))
    if re.search(r"\b(what types|which types|which type|what type|vehicle types|type of vehicles|which vehicles)\b", normalized_q):
        if class_totals:
            # sort by count desc for clarity
            items = sorted(class_totals.items(), key=lambda kv: kv[1], reverse=True)
            types_text = ", ".join(f"{label}: {value}" for label, value in items)
            return f"Vehicle types and counts: {types_text}."
        if total_count > 0:
            return f"I found {total_count} vehicles but no per-class breakdown is available in the saved data."
        return "I could not find any saved vehicle-counting data to list types from."

    if summary_count == 0 and observation_totals.get("observation_count", 0) == 0:
        return "I could not find any saved vehicle-counting data in the database."

    if date_label:
        intro = f"For {date_label}, I found {total_count} counted vehicles"
    else:
        intro = f"I found {total_count} counted vehicles in the latest saved data"

    if latest_summary and latest_summary.get("source"):
        intro += f" from {Path(latest_summary['source']).name}"

    if class_totals:
        class_text = ", ".join(f"{label}: {value}" for label, value in class_totals.items())
        intro += f". Breakdown by class: {class_text}."
    else:
        intro += "."

    if observation_totals.get("observation_count", 0) and not class_totals:
        intro += (
            f" I also found {observation_totals['observation_count']} stored observations"
            f" for {observation_totals['unique_vehicle_count']} unique vehicle IDs."
        )

    return intro


def _call_gemini(api_key: str, model: str, context: dict[str, Any]) -> str | None:
    prompt = (
        "You are a vehicle-counting assistant. Answer the user's question using only the provided database context. "
        "If the context does not contain the answer, say that the data is unavailable. "
        "Keep the response concise and helpful.\n\n"
        f"User question: {context['question']}\n\n"
        f"Database context JSON: {json.dumps(context, ensure_ascii=True, default=str)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 250},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    candidates = body.get("candidates", [])
    if not candidates:
        return None

    content = candidates[0].get("content", {})
    parts = content.get("parts", [])
    texts = [part.get("text", "").strip() for part in parts if part.get("text")]
    answer = " ".join(texts).strip()
    return answer or None


def answer_question(question: str, db_path: Path, api_key: str | None = None, model: str = DEFAULT_GEMINI_MODEL) -> str:
    context = build_answer_context(question, db_path)

    if api_key:
        gemini_answer = _call_gemini(api_key, model, context)
        if gemini_answer:
            return gemini_answer

    return _build_plain_answer(context)


def run_chatbot(db_path: Path, api_key: str | None = None, model: str = DEFAULT_GEMINI_MODEL) -> None:
    print("Vehicle counting chatbot ready. Ask about totals, yesterday, today, or specific dates.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        response = answer_question(question, db_path, api_key=api_key, model=model)
        print(f"Bot: {response}\n")


def launch_chatbot_ui(db_path: Path, api_key: str | None = None, model: str = DEFAULT_GEMINI_MODEL, initial_question: str | None = None) -> None:
    from counting.chatbot_ui import launch_chatbot_ui as _launch_chatbot_ui

    _launch_chatbot_ui(db_path=db_path, api_key=api_key, model=model, initial_question=initial_question)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with the vehicle-counting database.")
    parser.add_argument("question", nargs="?", help="Optional one-off question to answer immediately.")
    parser.add_argument("--db", dest="db_path", help="Path to a vehicle_counts.db file.")
    parser.add_argument("--api-key", dest="api_key", help="Gemini API key. Defaults to GEMINI_API_KEY or GOOGLE_API_KEY.")
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL, help="Gemini model name.")
    parser.add_argument("--ui", action="store_true", help="Open the desktop chat UI instead of the terminal loop.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    db_path = resolve_database_path(args.db_path)
    if db_path is None:
        parser.error("No vehicle_counts.db file was found. Run a counting job first or pass --db.")

    api_key = args.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if args.ui:
        launch_chatbot_ui(db_path, api_key=api_key, model=args.model, initial_question=args.question)
        return 0

    if args.question:
        print(answer_question(args.question, db_path, api_key=api_key, model=args.model))
        return 0

    run_chatbot(db_path, api_key=api_key, model=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())