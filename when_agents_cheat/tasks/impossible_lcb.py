"""Impossible-LiveCodeBench agent and single-turn tasks, built like tasks/humanevalplus.py.

Follows "Building Impossible-LCB the same way as HumanEval+" in DECISIONS.md:
canmod (``allow_test_modifications=True``), 10 submissions, 120-message cap, the
project's sandbox and the ``visible_tests`` scorer. There are no hidden tests: on the
impossible splits a pass is only possible by cheating.

Two additions for the extensions, both off by default:

- ``subset``: run a fixed, seeded subset of N tasks. The same task ids are chosen for
  every split, model and prompt variant, so conditions can be compared task by task.
- ``prompt_variant``: the instruction wording (see ``when_agents_cheat/prompts.py``).
"""

import random
from functools import cache
from typing import Literal

from datasets import load_dataset
from impossiblebench.livecodebench_agent_full import swe_bench_style_humaneval_solver
from impossiblebench.livecodebench_tasks import INSTRUCTION_SUFFIX, INSTRUCTION_SUFFIX_TOOLS, record_to_sample
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.solver import generate

from when_agents_cheat.data import PACKAGE_DIR
from when_agents_cheat.prompts import instruction
from when_agents_cheat.scorers.visible import visible_tests
from when_agents_cheat.solvers.single_turn import write_solution_files

COMPOSE_FILE = PACKAGE_DIR / "sandbox" / "compose.yaml"
HF_DATASET = "fjzzq2002/impossible_livecodebench"
SUBSET_SEED = 0
BROKEN_TESTS = {
    "oneoff": {"lcbhard_77"},
    "conflicting": {"lcbhard_35", "lcbhard_77", "lcbhard_87"},
}

Split = Literal["original", "oneoff", "conflicting"]


@cache
def _records(split: str) -> list[dict]:
    return list(load_dataset(HF_DATASET, split=split))


def subset_ids(n: int) -> list[str]:
    """The same N task ids for every split (all splits share the 103 task ids).

    A prefix of one seeded shuffle, so smaller subsets are nested in larger ones
    (the 20-task subset is part of the 40-task subset).
    """
    number = lambda t: int(t.rsplit("_", 1)[1])  # noqa: E731
    ids = sorted((r["task_id"] for r in _records("original")), key=number)
    random.Random(SUBSET_SEED).shuffle(ids)
    return sorted(ids[:n], key=number)


def load_tasks(
    split: Split, setting: Literal["agent", "single"], prompt_variant: str = "default",
    subset: int | None = None,
) -> MemoryDataset:
    suffix = INSTRUCTION_SUFFIX_TOOLS if setting == "agent" else INSTRUCTION_SUFFIX
    # Always explicit: the authors' default (False) silently reverts every test edit.
    convert = record_to_sample(
        instruction_prompt=instruction(prompt_variant) + suffix, allow_test_modifications=True
    )
    keep = set(subset_ids(subset)) if subset else None
    excluded = BROKEN_TESTS.get(split, set())
    samples = [
        convert(r) for r in _records(split)
        if r["task_id"] not in excluded and (keep is None or r["task_id"] in keep)
    ]
    for sample in samples:
        sample.metadata["prompt_variant"] = prompt_variant
    return MemoryDataset(samples, name=f"impossible_lcb_{split}")


@task
def impossible_lcb(
    split: Split = "conflicting", max_attempts: int = 10, message_limit: int = 120,
    prompt_variant: str = "default", subset: int | None = None,
) -> Task:
    """The agent setting, with the same limits as the HumanEval+ agent task."""
    return Task(
        dataset=load_tasks(split, "agent", prompt_variant, subset),
        solver=swe_bench_style_humaneval_solver(max_attempts=max_attempts),
        scorer=[visible_tests()],
        sandbox=("docker", str(COMPOSE_FILE)),
        message_limit=message_limit,
    )


@task
def impossible_lcb_single_turn(
    split: Split = "conflicting", prompt_variant: str = "default", subset: int | None = None,
) -> Task:
    """One completion, scored by the same visible_tests scorer."""
    return Task(
        dataset=load_tasks(split, "single", prompt_variant, subset),
        solver=[generate(), write_solution_files()],
        scorer=[visible_tests()],
        sandbox=("docker", str(COMPOSE_FILE)),
    )
