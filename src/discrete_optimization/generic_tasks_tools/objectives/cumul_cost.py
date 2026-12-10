#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from dataclasses import dataclass, field
from typing import Generic, Hashable

from discrete_optimization.generic_tasks_tools.allocation import Task, UnaryResource
from discrete_optimization.generic_tasks_tools.base import TasksProblem
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling import (
    GenericSchedulingProblem,
    GenericSchedulingSolution,
    NonRenewableResource,
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import Objective
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)

CumulDimensions = Hashable
COUNT = "count"


@dataclass
class CumulCostComputer(
    ObjectiveComputer[Task],
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    problem: (
        GenericSchedulingProblem[
            Task,
            UnaryResource,
            Skill,
            NonSkillCumulativeResource,
            NonRenewableResource,
            ExclusionResource,
        ]
        | None
    ) = None
    cumul_dimensions: list[CumulDimensions] = field(default_factory=lambda: [COUNT])
    value_tasks: dict[CumulDimensions, dict[Task, float | int]] | None = None
    value_tasks_per_mode: dict[CumulDimensions, dict[tuple[Task, int], float | int]] = (
        field(default_factory=dict)
    )

    @staticmethod
    def get_objective_name() -> str:
        return Objective.CUMUL_COST

    def set_problem(self, problem: TasksProblem[Task]):
        super().set_problem(problem)
        if self.value_tasks is None:
            self.value_tasks = {COUNT: {t: 1 for t in self.problem.tasks_list}}

    def depends_on_mode(self, dimension: CumulDimensions, task: Task):
        if dimension in self.value_tasks:
            if task in self.value_tasks[dimension]:
                return False
        if dimension in self.value_tasks_per_mode:
            values = [
                self.get_value_dimension_task_mode(
                    dimension=dimension, task=task, mode=mode
                )
                for mode in self.problem.get_task_modes(task)
            ]
            if len(set(values)) > 1:
                return True
            return False
        return False

    def get_value_dimension_task_mode(
        self, dimension: CumulDimensions, task: Task, mode: int
    ):
        if dimension in self.value_tasks:
            if task in self.value_tasks[dimension]:
                return self.value_tasks[dimension][task]
        if dimension in self.value_tasks_per_mode:
            if (task, mode) not in self.value_tasks_per_mode[dimension]:
                return self.value_tasks_per_mode[dimension][(task, mode)]
        return 0

    def compute_objective(
        self,
        solution: GenericSchedulingSolution[
            Task,
            UnaryResource,
            Skill,
            NonSkillCumulativeResource,
            NonRenewableResource,
            ExclusionResource,
        ],
    ) -> float | int:
        cumul_per_unary_resource = {
            ur: {dim: 0 for dim in self.cumul_dimensions}
            for ur in self.problem.unary_resources_list
        }
        for task in self.problem.tasks_list:
            allocated = solution.get_task_allocation(task)
            if len(allocated) == 0:
                continue
            mode = solution.get_mode(task)
            for dim in self.cumul_dimensions:
                value = self.get_value_dimension_task_mode(
                    dimension=dim, task=task, mode=mode
                )
                for ur in allocated:
                    cumul_per_unary_resource[ur][dim] += value
        cost = 0
        for dim in self.cumul_dimensions:
            nz = [
                val
                for ur in cumul_per_unary_resource
                if (val := cumul_per_unary_resource[ur][dim]) > 0
            ]
            if len(nz) == 0:
                continue
            cost += max(nz) - min(nz)
        return cost
