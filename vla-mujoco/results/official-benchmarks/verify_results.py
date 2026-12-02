import csv
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
TWIN_CONDITIONS = ("demo_clean", "demo_randomized")
DOJO_TASKS = {"push_T": 25, "insert_tubes": 50, "plug_in_charger": 50}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TWIN_EPISODE = re.compile(r"Success rate: (\d+)/(\d+).*current seed: (\d+)")


def verify_twin(condition):
    root = HERE / "robotwin" / condition
    log = ANSI.sub("", (root / "eval.log").read_text(encoding="utf-8"))
    outcomes = [tuple(map(int, match)) for match in TWIN_EPISODE.findall(log)]
    if len(outcomes) != 100:
        raise ValueError(f"{condition}: expected 100 episodes, found {len(outcomes)}")
    previous_wins = 0
    previous_seed = 99999
    for index, (wins, reported_index, seed) in enumerate(outcomes, start=1):
        if reported_index != index or wins - previous_wins not in (0, 1) or seed <= previous_seed:
            raise ValueError(f"{condition}: invalid episode record {outcomes[index - 1]}")
        previous_wins, previous_seed = wins, seed
    score = float((root / "_result.txt").read_text(encoding="utf-8").splitlines()[-1])
    if not math.isclose(score, previous_wins / 100):
        raise ValueError(f"{condition}: final score disagrees with the episode log")
    return ["RoboTwin", "pick_dual_bottles", condition, 0, 100, previous_wins, score, ""]


def verify_dojo(task, seed, count):
    path = HERE / "robodojo" / task / f"seed_{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    details = list(data["details"].values())
    ids = {record["layout_id"] for record in details}
    if data["eval_time"] != count or len(details) != count or ids != set(range(count)):
        raise ValueError(f"{path}: missing or duplicate evaluation layouts")
    if any(type(record["success"]) is not bool for record in details):
        raise ValueError(f"{path}: expected boolean success flags")
    successes = sum(record["success"] for record in details)
    if not math.isclose(data["success_rate"], successes / count):
        raise ValueError(f"{path}: aggregate success rate disagrees with the episodes")
    score = math.fsum(record["score"] for record in details) / count * 100
    if not math.isclose(data["score"], score, abs_tol=1e-9):
        raise ValueError(f"{path}: aggregate score disagrees with the episodes")
    return ["RoboDojo", task, "official_layouts", seed, count, successes, successes / count, score]


def main():
    rows = [verify_twin(condition) for condition in TWIN_CONDITIONS]
    rows.extend(
        verify_dojo(task, seed, count)
        for task, count in DOJO_TASKS.items()
        for seed in range(3)
    )
    with (HERE / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            ["benchmark", "task", "condition", "seed", "episodes", "successes", "success_rate", "score"]
        )
        writer.writerows(rows)
    print(f"Verified {len(rows)} groups and {sum(row[4] for row in rows)} episodes.")


if __name__ == "__main__":
    main()
