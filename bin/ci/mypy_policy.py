"""Per-file policy for a single complete mypy report."""

from typing import Dict, List


def compare(checked: int, findings: Dict[str, List[str]], floor: int, budgets: Dict[str, int]) -> List[str]:
    if type(checked) is not int or type(floor) is not int or floor < 1 or checked < floor:
        raise ValueError("invalid or reduced source scope")
    if any(type(count) is not int or count < 0 for count in budgets.values()):
        raise ValueError("baseline budgets must be non-negative integers")
    return [line for path, lines in findings.items() if len(lines) > budgets.get(path, 0) for line in lines]
