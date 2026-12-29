#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from typing import Generic

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.multimode_scheduling import (
    MultimodeSchedulingProblem,
)
from discrete_optimization.generic_tasks_tools.preemptive import (
    SchedulingPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.multimode_preemptive import (
    MultimodePreemptiveCpSolver,
    SinglemodePreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.multimode_scheduling import (
    MultimodeSchedulingOptalSolver,
    SinglemodeSchedulingOptalSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.preemptive import (
    SchedulingPreemptiveOptalSolver,
)


class MultimodePreemptiveProblem(
    MultimodeSchedulingProblem[Task], SchedulingPreemptiveProblem[Task]
):
    """Multimode scheduling + preemptive problem"""

    ...


class MultimodePreemptiveOptalSolver(
    MultimodePreemptiveCpSolver[Task],
    SchedulingPreemptiveOptalSolver[Task],
    MultimodeSchedulingOptalSolver[Task],
    Generic[Task],
):
    """Base class for optal solvers dealing with scheduling problems whose tasks durations depend only on mode."""

    ...


class SinglemodePreemptiveOptalSolver(
    SinglemodePreemptiveCpSolver[Task],
    MultimodePreemptiveOptalSolver[Task],
    SinglemodeSchedulingOptalSolver[Task],
):
    """Base class for optal solvers dealing with single mode scheduling problems with fixed tasks durations."""

    ...
