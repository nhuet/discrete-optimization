#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from abc import abstractmethod
from typing import Generic

import optalcp as cp

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import StartOrEnd
from discrete_optimization.generic_tasks_tools.solvers.cp.base.preemptive import (
    SchedulingPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.scheduling import (
    SchedulingOptalSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.utils import (
    get_interval_start_or_end_variable,
)


class SchedulingPreemptiveOptalSolver(
    SchedulingPreemptiveCpSolver[Task],
    SchedulingOptalSolver[Task],
    Generic[Task],
):
    @abstractmethod
    def get_subtask_interval(self, task: Task, i_subtask: int) -> cp.IntervalVar:
        """Return interval variable for the given subtask.

        This variable corresponds to the subtask schedule, whatever the mode, taking into account
        the presence/absence of the task.
        This is the main variable for optal.

        For a non-preemptible task and i_subtask==0, return the whole task interval.

        """
        pass

    def get_subtask_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd, i_subtask: int
    ) -> LinearExpr:
        itv = self.get_subtask_interval(task=task, i_subtask=i_subtask)
        return get_interval_start_or_end_variable(itv=itv, start_or_end=start_or_end)

    def get_subtask_is_present_variable(self, task: Task, i_subtask: int) -> LinearExpr:
        """Get the boolean variable whether the given subtask is present.

        Default implementation returns True for the first subtask of a mandatory task.
        To be overriden for optional or preemptible tasks to get an actual boolean variable.

        """
        return self.get_subtask_interval(task=task, i_subtask=i_subtask).presence()
