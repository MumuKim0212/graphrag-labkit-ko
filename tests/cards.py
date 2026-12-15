"""Experiment cards for tests: a variant config can only be run by labkit with a card whose sections 1-4 are written
(labkit.cards). `write_card` writes both, as a task would after `labkit new-card`."""

from pathlib import Path

CARD = """# {number}: {slug}

Status: planned

## 1. Hypothesis

- Change (one variable): {change}
- Failure it targets: multi-hop questions whose targets are reached by a cross-reference (test)
- Expected effect: more target pages in the context on the multi set

## 2. Measurement

- Compared against (reused, not rerun): dev_000_baseline_retrieval
- Proxy metric (step 4): target_recall (test)
- Split: dev
- Noise (step 3): none measured (test)

## 3. Go/no-go criteria (written before results)

- LLM-free gate: target_recall net gain of at least 1 question on dev
- Headroom gate: not used in this test
- Cost cap: at most 3 added units
- Adopt if (answer run): not run in this test

## 4. LLM budget

- Planned calls if the gates pass: none (retrieval only)
- Calls so far in the project: none

## 5. LLM-free results

- Gates passed? {gates}
"""


def write_card(project: Path, number: str, slug: str, change: str, config: str, gates: str = "no") -> str:
    """experiments/<number>-<slug>.md and configs/<number>-<slug>.yaml (`config` holds the changed keys, `gates` the
    section 5 answer: `n/a` lets labkit run an answer-step change); returns the
    config path relative to the project."""
    (project / "experiments").mkdir(exist_ok=True)
    (project / "experiments" / f"{number}-{slug}.md").write_text(CARD.format(number=number, slug=slug, change=change,
                                                                              gates=gates),
                                                                  encoding="utf-8")
    name = f"configs/{number}-{slug}.yaml"
    (project / name).write_text(f"base: baseline.yaml\nname: {number}_{slug.replace('-', '_')}\n"
                                f"card: experiments/{number}-{slug}.md\ndescription: {change}\n{config}",
                                encoding="utf-8")
    return name
