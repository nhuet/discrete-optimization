#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from dataclasses import dataclass, field

from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import Objective
from discrete_optimization.generic_tasks_tools.multimode import (
    MultimodeProblem,
    MultimodeSolution,
    Task,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)


@dataclass
class ModeCostComputer(ObjectiveComputer[Task]):
    problem: MultimodeProblem[Task] | None = None
    mode_cost: dict[Task, dict[int, int]] = field(default_factory=dict)

    @staticmethod
    def get_objective_name() -> str:
        return Objective.MODE_COST

    def get_mode_cost(self, task: Task, mode: int) -> float | int:
        if task in self.mode_cost:
            return self.mode_cost[task].get(mode, 0)
        return 0

    def has_any_mode_cost(self):
        return any(self.mode_cost[tm] != 0 for tm in self.mode_cost)

    def compute_objective(self, solution: MultimodeSolution[Task]) -> float | int:
        return sum(
            self.get_mode_cost(task=task, mode=solution.get_mode(task))
            for task in self.problem.tasks_list
        )
