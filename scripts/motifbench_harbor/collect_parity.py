#!/usr/bin/env python3
"""Collect MotifBench Scenario-2 parity results from both sides.

Reads upstream runner output directories (``--original``) and Harbor job
directories (``--harbor``), scores every run over the same task list (a task
without a reward counts as 0 for all of its queries), and writes a JSON summary
with per-run arrays, mean ± sample SEM, per-task comparisons, costs, API call
counts and a per-response model / reasoning check.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

METRICS = (
	("hit_at_5", "score_hit_at_5", "Hit@5 (micro)"),
	("hit_at_1", "score_hit_at_1", "Hit@1 (micro)"),
	("hit_at_10", "score_hit_at_10", "Hit@10 (micro)"),
	("mrr_at_20", "score_mrr_at_20", "MRR@20 (micro)"),
	("ndcg_at_10", "score_ndcg_at_10", "nDCG@10 (micro)"),
)
TRAJECTORY = "mini-swe-agent.trajectory.json"


def _load(path: Path) -> object:
	return json.loads(path.read_text(encoding="utf-8"))


def _obj(value: object) -> dict[str, object]:
	if not isinstance(value, dict):
		return {}
	return {str(key): item for key, item in value.items()}


def _num(value: object) -> float | None:
	if isinstance(value, bool) or not isinstance(value, (int, float)):
		return None
	return float(value)


def _f(value: object) -> float:
	return _num(value) or 0.0


def _i(value: object) -> int:
	return int(_f(value))


def task_query_counts(tasks_root: Path) -> dict[str, int]:
	counts: dict[str, int] = {}
	for task_dir in sorted(p for p in tasks_root.iterdir() if p.is_dir()):
		ground_truth = _obj(_load(task_dir / "tests" / "ground_truth.json"))
		queries = ground_truth.get("queries")
		if isinstance(queries, list):
			counts[task_dir.name] = len(queries)
	return counts


def trajectory_stats(path: Path, expected_model: str) -> dict[str, object]:
	"""Cost, API calls and per-response model / reasoning checks."""
	if not path.is_file():
		return {"present": False, "cost_usd": 0.0, "api_calls": 0}
	data = _obj(_load(path))
	info = _obj(data.get("info"))
	stats = _obj(info.get("model_stats"))
	config = _obj(info.get("config"))
	model_kwargs = _obj(_obj(config.get("model")).get("model_kwargs"))
	responses = 0
	wrong_model: list[str] = []
	reasoning_tokens = 0
	messages = data.get("messages")
	for message in messages if isinstance(messages, list) else []:
		response = _obj(_obj(_obj(message).get("extra")).get("response"))
		if not response:
			continue
		responses += 1
		model = response.get("model")
		if model != expected_model:
			wrong_model.append(str(model))
		details = _obj(_obj(response.get("usage")).get("completion_tokens_details"))
		tokens = _num(details.get("reasoning_tokens"))
		if tokens:
			reasoning_tokens += int(tokens)
	return {
		"present": True,
		"cost_usd": _num(stats.get("instance_cost")) or 0.0,
		"api_calls": int(_num(stats.get("api_calls")) or 0),
		"responses": responses,
		"wrong_model_responses": wrong_model,
		"reasoning_tokens": reasoning_tokens,
		"config_reasoning_effort": model_kwargs.get("reasoning_effort"),
		"mini_version": info.get("mini_version"),
		"exit_status": info.get("exit_status"),
	}


def original_run(run_dir: Path, expected_model: str) -> dict[str, dict[str, object]]:
	result_paths = sorted(run_dir.glob("result_original_trial*.json"))
	if len(result_paths) != 1:
		raise ValueError(f"{run_dir}: expected one result_original_trial*.json")
	result = _obj(_load(result_paths[0]))
	trial_index = result.get("trial_index")
	rows: dict[str, dict[str, object]] = {}
	tasks = result.get("tasks")
	for row in tasks if isinstance(tasks, list) else []:
		task = _obj(row)
		task_id = str(task.get("task_id"))
		agent_dir = run_dir / f"trial_{trial_index}" / task_id / "agent"
		rows[task_id] = {
			"reward": _obj(task.get("reward")) or None,
			"error": task.get("error"),
			"trajectory": trajectory_stats(agent_dir / TRAJECTORY, expected_model),
		}
	return rows


def harbor_run(job_dir: Path, expected_model: str) -> dict[str, dict[str, object]]:
	rows: dict[str, dict[str, object]] = {}
	for trial_dir in sorted(p for p in job_dir.iterdir() if p.is_dir()):
		result_path = trial_dir / "result.json"
		if not result_path.is_file():
			continue
		result = _obj(_load(result_path))
		task_id = trial_dir.name.split("__", 1)[0]
		reward_path = trial_dir / "verifier" / "reward.json"
		reward = (
			_obj(_load(reward_path))
			if reward_path.is_file()
			else _obj(_obj(result.get("verifier_result")).get("rewards"))
		)
		exception = _obj(result.get("exception_info"))
		if task_id in rows:
			raise ValueError(f"{job_dir}: duplicate trial for {task_id}")
		rows[task_id] = {
			"reward": reward or None,
			"error": exception.get("exception_type") if exception else None,
			"trajectory": trajectory_stats(
				trial_dir / "agent" / TRAJECTORY, expected_model
			),
		}
	return rows


def score_run(
	rows: dict[str, dict[str, object]], counts: dict[str, int]
) -> dict[str, object]:
	total = sum(counts.values())
	metrics: dict[str, float] = {}
	for key, score_key, _ in METRICS:
		weighted = 0.0
		for task_id, n_queries in counts.items():
			reward = _obj(rows.get(task_id, {}).get("reward"))
			weighted += (_num(reward.get(score_key)) or 0.0) * n_queries
		metrics[f"micro_{key}"] = weighted / total
	per_task = {
		task_id: _num(_obj(rows.get(task_id, {}).get("reward")).get("reward")) or 0.0
		for task_id in counts
	}
	metrics["macro_hit_at_5"] = sum(per_task.values()) / len(per_task)
	trajectories = [_obj(row.get("trajectory")) for row in rows.values()]
	return {
		"metrics": metrics,
		"per_task_hit_at_5": per_task,
		"n_tasks_expected": len(counts),
		"n_tasks_present": sum(1 for task_id in counts if task_id in rows),
		"n_rewarded": sum(
			1 for task_id in counts if _obj(rows.get(task_id, {}).get("reward"))
		),
		"errors": {
			task_id: row.get("error")
			for task_id, row in rows.items()
			if row.get("error")
		},
		"cost_usd": sum(_f(t.get("cost_usd")) for t in trajectories),
		"api_calls": sum(_i(t.get("api_calls")) for t in trajectories),
		"responses": sum(_i(t.get("responses")) for t in trajectories),
		"wrong_model_responses": sum(
			len(wrong)
			if isinstance(wrong := t.get("wrong_model_responses"), list)
			else 0
			for t in trajectories
		),
		"reasoning_tokens": sum(_i(t.get("reasoning_tokens")) for t in trajectories),
		"config_reasoning_efforts": sorted(
			{str(t.get("config_reasoning_effort")) for t in trajectories}
		),
		"mini_versions": sorted({str(t.get("mini_version")) for t in trajectories}),
	}


def mean_sem(values: list[float]) -> tuple[float, float | None]:
	mean = sum(values) / len(values)
	if len(values) < 2:
		return mean, None
	return mean, statistics.stdev(values) / math.sqrt(len(values))


def fmt(values: list[float]) -> str:
	mean, sem = mean_sem(values)
	return f"{mean:.4f} ± {sem:.4f}" if sem is not None else f"{mean:.4f}"


def summarize(
	original: list[dict[str, object]], harbor: list[dict[str, object]]
) -> dict[str, object]:
	table = []
	for key, _, label in (*METRICS, ("macro_hit_at_5", "", "Hit@5 (macro)")):
		metric_key = key if key.startswith("macro") else f"micro_{key}"
		left = [_f(_obj(run["metrics"])[metric_key]) for run in original]
		right = [_f(_obj(run["metrics"])[metric_key]) for run in harbor]
		row: dict[str, object] = {
			"metric": label,
			"original_runs": left,
			"harbor_runs": right,
		}
		if left:
			row["original"] = fmt(left)
		if right:
			row["harbor"] = fmt(right)
		if left and right:
			row["ranges_overlap"] = max(left) >= min(right) and max(right) >= min(left)
		table.append(row)
	per_task: list[dict[str, object]] = []
	task_ids = list(_obj(original[0]["per_task_hit_at_5"])) if original else []
	wins = losses = ties = 0
	for task_id in task_ids:
		left = [_f(_obj(run["per_task_hit_at_5"])[task_id]) for run in original]
		right = [_f(_obj(run["per_task_hit_at_5"])[task_id]) for run in harbor]
		left_mean = sum(left) / len(left)
		right_mean = sum(right) / len(right) if right else float("nan")
		if right:
			if right_mean > left_mean + 1e-12:
				wins += 1
			elif right_mean < left_mean - 1e-12:
				losses += 1
			else:
				ties += 1
		per_task.append(
			{
				"task_id": task_id,
				"original_runs": left,
				"harbor_runs": right,
				"original_mean": left_mean,
				"harbor_mean": right_mean,
			}
		)
	return {
		"table": table,
		"per_task": per_task,
		"harbor_vs_original": {"wins": wins, "losses": losses, "ties": ties},
		"cost_usd": {
			"original": sum(_f(run["cost_usd"]) for run in original),
			"harbor": sum(_f(run["cost_usd"]) for run in harbor),
		},
		"api_calls": {
			"original": sum(_i(run["api_calls"]) for run in original),
			"harbor": sum(_i(run["api_calls"]) for run in harbor),
		},
	}


def main(argv: list[str] | None = None) -> dict[str, object]:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--tasks-root", type=Path, required=True)
	parser.add_argument("--original", type=Path, action="append", default=[])
	parser.add_argument("--harbor", type=Path, action="append", default=[])
	parser.add_argument("--model", default="gpt-5.4-mini-2026-03-17")
	parser.add_argument("--task-ids", nargs="*", default=None)
	parser.add_argument("--output", type=Path, default=None)
	args = parser.parse_args(argv)
	counts = task_query_counts(args.tasks_root)
	if args.task_ids:
		counts = {task_id: counts[task_id] for task_id in args.task_ids}
	original = [
		{"path": str(path), **score_run(original_run(path, args.model), counts)}
		for path in args.original
	]
	harbor = [
		{"path": str(path), **score_run(harbor_run(path, args.model), counts)}
		for path in args.harbor
	]
	summary = {
		"schema_version": 1,
		"expected_model": args.model,
		"n_queries": sum(counts.values()),
		"task_ids": list(counts),
		"original_runs": original,
		"harbor_runs": harbor,
		**summarize(original, harbor),
	}
	text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
	if args.output:
		args.output.parent.mkdir(parents=True, exist_ok=True)
		args.output.write_text(text, encoding="utf-8")
	print(text)
	return summary


if __name__ == "__main__":
	main()
