#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from dataclasses import dataclass, field
from typing import Generic, Protocol

from discrete_optimization.generic_tasks_tools.allocation import (
    AllocationProblem,
    AllocationSolution,
    MultiModeAllocationSolution,
    Task,
    UnaryResource,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import Objective
from discrete_optimization.generic_tasks_tools.multimode import (
    MultimodeProblem,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)


@dataclass
class AllocationCostComputer(ObjectiveComputer[Task], Generic[Task, UnaryResource]):
    problem: AllocationProblem[Task, UnaryResource] | None = None
    cost_allocation_resource_to_task: dict[Task, dict[UnaryResource, int]] = field(
        default_factory=dict
    )

    @staticmethod
    def get_objective_name() -> str:
        return Objective.ALLOCATION_COST

    def get_cost_allocation_resource_to_task(
        self, task: Task, unary_resource: UnaryResource
    ) -> float | int:
        if task in self.cost_allocation_resource_to_task:
            return self.cost_allocation_resource_to_task[task].get(unary_resource, 0)
        return 0

    def has_any_cost_allocation(self):
        return any(
            self.cost_allocation_resource_to_task[tm][u] != 0
            for tm in self.cost_allocation_resource_to_task
            for u in self.cost_allocation_resource_to_task[tm]
        )

    def compute_objective(
        self, solution: AllocationSolution[Task, UnaryResource]
    ) -> float | int:
        return sum(
            self.get_cost_allocation_resource_to_task(
                task=task, unary_resource=unary_resource
            )
            for task in self.problem.tasks_list
            for unary_resource in solution.get_task_allocation(task=task)
        )


class MultimodeAllocationProblem(
    AllocationProblem[Task, UnaryResource], MultimodeProblem[Task], Protocol
):
    pass


@dataclass
class AllocationCostComputerMultimode(
    ObjectiveComputer[Task], Generic[Task, UnaryResource]
):
    problem: MultimodeAllocationProblem[Task, UnaryResource] | None = None
    cost_allocation_resource_to_task_mode: dict[
        tuple[Task, int], dict[UnaryResource, int]
    ] = field(default_factory=dict)

    @staticmethod
    def get_objective_name() -> str:
        return Objective.ALLOCATION_COST

    def get_cost_allocation_resource_to_task_mode(
        self, task: Task, mode: int, unary_resource: UnaryResource
    ) -> float | int:
        if (task, mode) in self.cost_allocation_resource_to_task_mode:
            return self.cost_allocation_resource_to_task_mode[task, mode].get(
                unary_resource, 0
            )
        return 0

    def get_tasks_having_cost(self):
        return set(
            t
            for t, m in self.cost_allocation_resource_to_task_mode
            if self.cost_allocation_resource_to_task_mode[t, m] != 0
        )

    def has_any_cost_allocation(self):
        return any(
            self.cost_allocation_resource_to_task_mode[tm][u] != 0
            for tm in self.cost_allocation_resource_to_task_mode
            for u in self.cost_allocation_resource_to_task_mode[tm]
        )

    def compute_objective(
        self, solution: MultiModeAllocationSolution[Task, UnaryResource]
    ) -> float | int:
        return sum(
            self.get_cost_allocation_resource_to_task_mode(
                task=task, mode=solution.get_mode(task), unary_resource=unary_resource
            )
            for task in self.problem.tasks_list
            for unary_resource in solution.get_task_allocation(task=task)
        )
