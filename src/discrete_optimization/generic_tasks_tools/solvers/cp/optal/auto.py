#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

import logging
from typing import Generic, Optional

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.enums import AbsentValue, StartOrEnd
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import (
    RawSolution,
    SubTaskVariable,
    TaskVariable,
)
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.scheduling import (
    Task,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.auto import (
    GenericSchedulingAutoCpSolver,
    SinglemodeGenericSchedulingAutoCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import (
    LinearExpr,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.generic_scheduling import (
    GenericSchedulingOptalSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.utils import (
    get_interval_start_or_end_variable,
)
from discrete_optimization.generic_tools.do_problem import (
    Solution,
)

try:
    import optalcp as cp
except ImportError:
    cp = None


logger = logging.getLogger(__name__)

AnyResource = NonRenewableResource | UnaryResource | Skill | NonSkillCumulativeResource


class GenericSchedulingAutoOptalSolver(
    GenericSchedulingOptalSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
    GenericSchedulingAutoCpSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    """Generic optal solver for scheduling problems (with or without allocation).

    The needed variables are automatically created, with common constraints (precedence, resource capacity).
    The objective is set by default to global makespan but can be changed by modifying `solver.default_objective` value.

    This solver class needs still to be derived to create a solution from the proper class.
    You will need at least to implement the conversion from the task variables to the actual solution object.

    If custom constraints are needed, override `init_model()`.
    If a custom objective is needed, set `solver.default_objective` to `Objective.CUSTOM` so that no objective is set
    by default and override `init_model()` to define your objective.

    """

    subtask_interval_variables: dict[Task, cp.IntervalVar]
    task_interval_variables: dict[Task, cp.IntervalVar]
    modes_intervals: dict[tuple[Task, int, int], cp.IntervalVar]
    modes_task_intervals: dict[tuple[Task, int], cp.IntervalVar]
    allocation_intervals: dict[tuple[Task, int, UnaryResource], cp.IntervalVar]

    def _create_variables(self):
        self._create_interval_variables()
        self._create_interval_mode_variables()
        self._create_allocation_intervals()
        self._create_skill_variables()
        if self.use_energy_constraints:
            self._create_energy_variables()

    def _reset_variables(self):
        super()._reset_variables()
        self.task_interval_variables = {}
        self.modes_task_intervals = {}

    def _create_interval_variables(self):
        for task in self.problem.tasks_list:
            nb_max_subtasks = self.problem.get_nb_max_subtasks(task)
            self.i_last_subtask[task] = nb_max_subtasks - 1
            self.nb_subtasks[task] = nb_max_subtasks
            task_optional = (
                self.create_present_task_variables_for_all_tasks
                or self.problem.is_optional(task)
            )
            for i_subtask in range(nb_max_subtasks):
                if i_subtask == 0:
                    # first subtask presence = task presence
                    subtask_optional = task_optional
                else:
                    subtask_optional = True

                subtask_interval = self.cp_model.interval_var(
                    start=(
                        self.get_subtask_start_or_end_lower_bound(
                            task=task,
                            start_or_end=StartOrEnd.START,
                            i_subtask=i_subtask,
                        ),
                        self.get_subtask_start_or_end_upper_bound(
                            task=task,
                            start_or_end=StartOrEnd.START,
                            i_subtask=i_subtask,
                        ),
                    ),
                    end=(
                        self.get_subtask_start_or_end_lower_bound(
                            task=task,
                            start_or_end=StartOrEnd.END,
                            i_subtask=i_subtask,
                        ),
                        self.get_subtask_start_or_end_upper_bound(
                            task=task,
                            start_or_end=StartOrEnd.END,
                            i_subtask=i_subtask,
                        ),
                    ),
                    length=(
                        self.problem.get_min_duration_subtask(
                            task=task,
                            i_subtask=i_subtask,
                            # absent subtask has absent duration, no need for 0 duration
                            absent_subtask_as_zero_duration=False,
                        ),
                        self.problem.get_max_duration_subtask(
                            task=task, i_subtask=i_subtask
                        ),
                    ),
                    optional=subtask_optional,
                    name=f"interval_{task}_{i_subtask}",
                )
                self.subtask_interval_variables[task, i_subtask] = subtask_interval
                if i_subtask > 0:
                    # subtask present only if previous is
                    previous_subtask_interval = self.subtask_interval_variables[
                        task, i_subtask - 1
                    ]
                    if previous_subtask_interval.optional:
                        self.cp_model.implies(
                            ~previous_subtask_interval.presence(),
                            ~subtask_interval.presence(),
                        )
                    # min-duration (NB: absent variable satisfies all constraints)
                    self.cp_model.enforce(
                        subtask_interval.length()
                        >= self.problem.get_min_duration_per_subtask(task)
                    )
                    # min-timelag (NB: constraint satisfied if one interval is absent)
                    self.cp_model.end_at_start(
                        previous_subtask_interval,
                        subtask_interval,
                        self.problem.get_min_timelag_between_subtasks(task),
                    )

            # add min-duration constraint for first subtask, only if preempted ie next subtask is present
            if nb_max_subtasks > 1 and not self.no_scheduling:
                self.cp_model.implies(
                    self.subtask_interval_variables[(task, 1)].presence(),
                    self.subtask_interval_variables[(task, 0)].length()
                    >= self.problem.get_min_duration_per_subtask(task),
                )

            # task interval = span over all subtasks intervals
            if nb_max_subtasks > 1:
                task_interval = self.cp_model.interval_var(
                    start=(
                        self.get_subtask_start_or_end_lower_bound(
                            task=task,
                            start_or_end=StartOrEnd.START,
                            i_subtask=0,
                        ),
                        self.get_subtask_start_or_end_upper_bound(
                            task=task,
                            start_or_end=StartOrEnd.START,
                            i_subtask=0,
                        ),
                    ),
                    end=(
                        self.get_subtask_start_or_end_lower_bound(
                            task=task,
                            start_or_end=StartOrEnd.END,
                            i_subtask=nb_max_subtasks - 1,
                        ),
                        self.get_subtask_start_or_end_upper_bound(
                            task=task,
                            start_or_end=StartOrEnd.END,
                            i_subtask=nb_max_subtasks - 1,
                        ),
                    ),
                    length=(
                        self.problem.get_min_duration(
                            task=task,
                        ),
                        self.problem.get_max_duration(
                            task=task,
                        ),
                    ),
                    optional=task_optional,
                    name=f"interval_{task}",
                )
                task_interval.span(
                    self.subtask_interval_variables[task, i_subtask]
                    for i_subtask in range(nb_max_subtasks)
                )
            else:
                task_interval = self.subtask_interval_variables[task, 0]
            self.task_interval_variables[task] = task_interval

    def _create_interval_mode_variables(self):
        for task in self.problem.tasks_list:
            task_interval = self.task_interval_variables[task]
            modes = self.problem.get_task_modes(task)
            for i_subtask in range(self.nb_subtasks[task]):
                subtask_interval = self.subtask_interval_variables[task, i_subtask]
                if len(modes) == 1:
                    mode = next(iter(modes))
                    self.modes_intervals[task, i_subtask, mode] = subtask_interval
                else:
                    for mode in modes:
                        subtask_mode_interval = self.cp_model.interval_var(
                            start=(
                                subtask_interval.start_min,
                                subtask_interval.start_max,
                            ),
                            end=(subtask_interval.end_min, subtask_interval.end_max),
                            length=(
                                self.problem.get_min_duration_subtask_mode(
                                    task=task, i_subtask=i_subtask, mode=mode
                                ),
                                self.problem.get_max_duration_subtask_mode(
                                    task=task, i_subtask=i_subtask, mode=mode
                                ),
                            ),
                            optional=True,
                            name=f"interval_mode_{task}_{i_subtask}_{mode}",
                        )
                        self.modes_intervals[task, i_subtask, mode] = (
                            subtask_mode_interval
                        )
                        if i_subtask > 0:
                            # subtask present only if previous is
                            previous_subtask_mode_interval = self.modes_intervals[
                                task, i_subtask - 1, mode
                            ]
                            if previous_subtask_mode_interval.optional:
                                self.cp_model.implies(
                                    ~previous_subtask_mode_interval.presence(),
                                    ~subtask_mode_interval.presence(),
                                )
                            # min-duration (NB: absent variable satisfies all constraints)
                            self.cp_model.enforce(
                                subtask_mode_interval.length()
                                >= self.problem.get_min_duration_per_subtask(task)
                            )
                            # min-timelag (NB: constraint satisfied if one interval is absent)
                            self.cp_model.end_at_start(
                                previous_subtask_mode_interval,
                                subtask_mode_interval,
                                self.problem.get_min_timelag_between_subtasks(task),
                            )

                    # subtask interval must be one of the mode subtask intervals
                    subtask_interval.alternative(
                        self.modes_intervals[task, i_subtask, mode] for mode in modes
                    )

            # add min-duration constraint for first subtask, only if preempted ie next subtask is present
            if self.nb_subtasks[task] > 1 and len(modes) > 1 and not self.no_scheduling:
                for mode in modes:
                    self.cp_model.implies(
                        self.modes_intervals[(task, 1, mode)].presence(),
                        self.modes_intervals[(task, 0, mode)].length()
                        >= self.problem.get_min_duration_per_subtask(task),
                    )

            if len(modes) > 1:
                if self.nb_subtasks[task] == 1:
                    for mode in modes:
                        self.modes_task_intervals[task, mode] = self.modes_intervals[
                            task, 0, mode
                        ]
                else:
                    for mode in modes:
                        task_mode_interval = self.cp_model.interval_var(
                            start=(
                                task_interval.start_min,
                                task_interval.start_max,
                            ),
                            end=(
                                task_interval.end_min,
                                task_interval.end_max,
                            ),
                            length=(
                                self.problem.get_task_mode_duration(
                                    task=task, mode=mode
                                ),
                                self.problem.get_max_duration(
                                    task=task,
                                ),
                            ),
                            optional=True,
                            name=f"interval_task_mode_{task}",
                        )
                        task_mode_interval.span(
                            self.modes_intervals[task, i_subtask, mode]
                            for i_subtask in range(self.nb_subtasks[task])
                        )
                        self.modes_task_intervals[task, mode] = task_mode_interval
                        # active duration == mode duration
                        self.cp_model.implies(
                            task_mode_interval.presence(),
                            self.cp_model.sum(
                                self.cp_model.guard(
                                    self.modes_intervals[task, i_subtask, mode].length()
                                )
                                for i_subtask in range(self.nb_subtasks[task])
                            )
                            == self.problem.get_task_mode_duration(
                                task=task, mode=mode
                            ),
                        )
            else:
                mode = next(iter(modes))
                self.modes_task_intervals[task, mode] = task_interval
                if self.nb_subtasks[task] > 1:
                    # active duration == mode duration
                    active_duration_constraint = self.cp_model.sum(
                        self.cp_model.guard(
                            self.subtask_interval_variables[task, i_subtask].length()
                        )
                        for i_subtask in range(self.nb_subtasks[task])
                    ) == self.problem.get_task_mode_duration(task=task, mode=mode)
                    if task_interval.optional:
                        self.cp_model.implies(
                            task_interval.presence(), active_duration_constraint
                        )
                    else:
                        self.cp_model.enforce(active_duration_constraint)

    def _create_allocation_intervals(self):
        for task in self.problem.tasks_list:
            for i_subtask in range(self.nb_subtasks[task]):
                subtask_interval = self.subtask_interval_variables[task, i_subtask]
                subtask_allocation_intervals = []
                for unary_resource in self.problem.unary_resources_list:
                    if self.is_compatible_task_unary_resource(
                        task=task, unary_resource=unary_resource
                    ):
                        allocation_interval = self.cp_model.interval_var(
                            start=(
                                subtask_interval.start_min,
                                subtask_interval.start_max,
                            ),
                            end=(subtask_interval.end_min, subtask_interval.end_max),
                            length=(
                                subtask_interval.length_min,
                                subtask_interval.length_max,
                            ),
                            optional=True,
                            name=f"interval_allocated_{task}_{i_subtask}_{unary_resource}",
                        )
                        self.allocation_intervals[task, i_subtask, unary_resource] = (
                            allocation_interval
                        )
                        # synchro start and end
                        allocation_interval.start_at_start(subtask_interval)
                        allocation_interval.end_at_end(subtask_interval)
                        # cannot exist if the task is absent i.e. the main interval is absent
                        self.cp_model.implies(
                            ~subtask_interval.presence(),
                            ~allocation_interval.presence(),
                        )
                        subtask_allocation_intervals.append(allocation_interval)
                # redundant alternative constraint if exactly one resource will be allocated
                if self.exactly_one_unary_resource_per_task or (
                    # if use only skill to allocate, at_most_one_unary_resource_per_task is exactly one for each task needing a skill
                    self.at_most_one_unary_resource_per_task
                    and self.use_only_skill_to_allocate
                ):
                    # main interval is one of the allocation intervals
                    # (this is a redundant constraint but maybe useful to the solver)
                    if len(subtask_allocation_intervals) > 0:
                        subtask_interval.alternative(subtask_allocation_intervals)

    def get_duration_variable(
        self, task: Task, task_interval_will_exist: Optional[bool] = None
    ) -> LinearExpr:
        return self.task_interval_variables[task].length()

    def get_task_interval(self, task: Task) -> cp.IntervalVar:
        """Return the interval spanning over all subtasks."""
        return self.task_interval_variables[task]

    def get_subtask_interval(self, task: Task, i_subtask: int) -> cp.IntervalVar:
        return self.subtask_interval_variables[task, i_subtask]

    def get_active_duration_variable(
        self, task: Task, task_interval_will_exist: Optional[bool] = None
    ) -> LinearExpr:
        if self.problem.is_task_calendar_preempted(task=task):
            raise NotImplementedError()
        else:
            if self.nb_subtasks[task] > 1:
                return self.cp_model.sum(
                    self.cp_model.guard(
                        self.subtask_interval_variables[task, i_subtask].length()
                    )
                    for i_subtask in range(self.nb_subtasks[task])
                )
            else:
                return self.subtask_interval_variables[task, 0].length()

    def get_task_is_present_variable(self, task: Task) -> LinearExpr:
        return self.task_interval_variables[task].presence()

    def get_subtask_is_present_variable(self, task: Task, i_subtask: int) -> LinearExpr:
        return self.subtask_interval_variables[task, i_subtask].presence()

    def get_subtask_unary_resource_interval(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int
    ) -> cp.IntervalVar:
        return self.allocation_intervals[task, i_subtask, unary_resource]

    def get_task_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd
    ) -> LinearExpr:
        return get_interval_start_or_end_variable(
            itv=self.get_task_interval(task), start_or_end=start_or_end
        )

    def get_subtask_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd, i_subtask: int
    ) -> LinearExpr:
        return get_interval_start_or_end_variable(
            itv=self.get_subtask_interval(task=task, i_subtask=i_subtask),
            start_or_end=start_or_end,
        )

    def get_task_mode_is_present_variable(self, task: Task, mode: int) -> LinearExpr:
        return self.modes_task_intervals[task, mode].presence()

    def get_task_mode_interval(self, task: Task, mode: int) -> cp.IntervalVar:
        return self.modes_task_intervals[task, mode]

    def get_subtask_mode_interval(
        self, task: Task, mode: int, i_subtask: int
    ) -> cp.IntervalVar:
        return self.modes_intervals[task, i_subtask, mode]

    def retrieve_solution(self, result: "cp.Solution") -> Solution:
        # construct generic tasks variables
        raw_sol = self.retrieve_tasks_variables_optal(solution=result)
        # convert to specific solution type
        return self.convert_task_variables_to_solution(raw_sol=raw_sol)

    def retrieve_tasks_variables_optal(
        self, solution: "cp.Solution"
    ) -> RawSolution[Task, UnaryResource, Skill]:
        """Construct each task variable from the optal internal solution.

        We cannot use the generic `retrieve_tasks_variables()` as the way to retrieve the value of a given expression
        or variable may vary. Often we need to go back to the interval variable it is derived from.

        This method will be called in `self.retrieve_solution()` before `self.convert_task_variables_to_solution()`.

        Args:
            solution:

        Returns:
            the task variables for the intermediate solution

        """

        def get_skill_used(
            task: Task, i_subtask: int, unary_resource: UnaryResource
        ) -> set[Skill]:
            """Get set of skills used by unary resource for the task

            Hypothesis: the unary resource is allocated to the task. No need to check it again.

            Args:
                task:
                i_subtask:
                unary_resource:

            Returns:

            """
            try:
                skill_variables = self.skill_variables[task, i_subtask, unary_resource]
            except KeyError:
                return set()
            else:
                skills = set()
                for skill, skill_var in skill_variables.items():
                    if isinstance(skill_var, cp.BoolExpr):
                        # When skill_var is not a variable but an expression,
                        # we cannot use `solution.get_value()` on it (with optal 2026.11.0)
                        # It is the case where the use of the skill is directly
                        # defined by the fact that the unary resource is allocated to the task.
                        # As `get_skill_used()` is called only when `unary_resource` is allocated,
                        # we add the skill.
                        skills.add(skill)
                    else:  # bool variable
                        skill_used = solution.get_value(skill_variables[skill])
                        if skill_used > 0:
                            skills.add(skill)
                return skills

        task_variables = {}
        for task in self.problem.tasks_list:
            itv = self.get_task_interval(task)
            is_present = solution.is_present(itv)
            if not is_present:
                task_variables[task] = TaskVariable(
                    subtasks=[],
                    mode=AbsentValue.ABSENT,
                )
            else:
                modes = self.problem.get_task_modes(task)
                mode = AbsentValue.ABSENT
                if len(modes) == 1:
                    mode = next(iter(modes))
                else:
                    for mode in modes:
                        if solution.is_present(
                            self.get_task_mode_interval(task=task, mode=mode)
                        ):
                            break
                subtasks = []
                for i_subtask in range(self.nb_subtasks[task]):
                    if self.no_scheduling:
                        # no scheduling: as if all tasks happen simultaneously at [0, 1)
                        start = 0
                        end = 1
                    else:
                        subtask_itv = self.get_subtask_interval(
                            task=task, i_subtask=i_subtask
                        )
                        if not solution.is_present(subtask_itv):
                            # no more subtasks
                            break
                        start, end = solution.get_value(subtask_itv)
                    allocated = {
                        unary_resource: get_skill_used(
                            task=task,
                            i_subtask=i_subtask,
                            unary_resource=unary_resource,
                        )
                        for unary_resource in self.problem.unary_resources_list
                        if (
                            (task, i_subtask, unary_resource)
                            in self.allocation_intervals
                            and solution.is_present(
                                self.allocation_intervals[
                                    task, i_subtask, unary_resource
                                ]
                            )
                        )
                    }
                    subtasks.append(
                        SubTaskVariable(
                            start=start,
                            end=end,
                            allocated=allocated,
                        )
                    )
                task_variables[task] = TaskVariable(
                    subtasks=subtasks,
                    mode=mode,
                )
        metadata = {}
        # Stores other decision
        for c in (
            self.problem.get_flexible_gap_blocking_constraints()
            + self.problem.get_span_blocking_constraints()
        ):
            if c.has_a_choice():
                tag = c.metadata.name_choice
                choice = None
                for val in self._choices_blocking_constraint_vars[tag]:
                    if solution.get_value(
                        self._choices_blocking_constraint_vars[tag][val]
                    ):
                        choice = val
                        break
                metadata[tag] = choice

        return RawSolution(task_variables=task_variables, metadata=metadata)


class SinglemodeGenericSchedulingAutoOptalSolver(
    SinglemodeGenericSchedulingAutoCpSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
    GenericSchedulingAutoOptalSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    """Subclass of GenericSchedulingAutoOptalSolver for single mode problems.

    Give access to task intervals without dealing with modes.

    """

    ...
