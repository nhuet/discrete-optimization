#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from typing import Generic

from discrete_optimization.generic_tasks_tools.allocation import (
    UnaryResource,
)
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.solvers.cp.base.allocation import (
    MultimodeAllocationCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.allocation_preemptive import (
    AllocationPreemptiveCpSolver,
    MultimodeAllocationPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.preemptive import (
    SchedulingPreemptiveOptalSolver,
)


class AllocationPreemptiveOptalSolver(
    AllocationPreemptiveCpSolver[Task, UnaryResource],
    SchedulingPreemptiveOptalSolver[Task],
    Generic[Task, UnaryResource],
):
    """Mixin for optal solvers for allocation problems with preemtible tasks.

    The allocated unary resources can change from a subtask to another one, when a task is preempted.

    """

    ...


class MultimodeAllocationPreemptiveOptalSolver(
    MultimodeAllocationPreemptiveCpSolver[Task, UnaryResource],
    AllocationPreemptiveOptalSolver[Task, UnaryResource],
    MultimodeAllocationCpSolver[Task, UnaryResource],
): ...
