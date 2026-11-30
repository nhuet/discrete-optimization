#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
from abc import abstractmethod

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import AbsentValue
from discrete_optimization.generic_tasks_tools.scheduling import (
    SchedulingProblem,
    SchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override

logger = logging.getLogger(__name__)


class SchedulingPreemptiveProblem(SchedulingProblem[Task]):
    @optional_override
    def get_nb_max_preemptions(self, task: Task) -> int:
        """Get the maximum number of preemptions allowed for the task."""
        return 0

    @optional_override
    def get_min_duration_per_subtask(self, task: Task) -> int:
        """Get minimum duration a task must be performed before being preempted.

        It corresponds to the minimum duration of each subtask.
        Default to 1, i.e. preemption possible at each time step.

        """
        return 1

    def is_preemptible(self, task: Task) -> bool:
        """Tell wether a task is preemptible, i.e. can be split into several subtasks."""
        return self.get_nb_max_preemptions(task) > 0

    def get_nb_max_subtasks(self, task: Task) -> int:
        """Get the maximum number of subtasks allowed to perform the task."""
        return self.get_nb_max_preemptions(task) + 1

    def has_preemptible_tasks(self) -> bool:
        """The problem has any preemptible task."""
        return any(self.is_preemptible(task) for task in self.tasks_list)


class SchedulingPreemptiveSolution(SchedulingSolution[Task]):
    problem: SchedulingPreemptiveProblem[Task]

    @abstractmethod
    def get_subtasks_intervals(self, task: Task) -> list[tuple[int, int]]:
        """Get start and end times of each subtask required to perform the given task.

        Will return a list of the form
            [(start_1, end_1), ..., (start_k, end_k)]
        with start_i, end_i being the start and end times of i-th subtask,
        and k being the number of subtasks (i.e. number of preemptions + 1).

        The times must be increasing and verify:
            start_i < end_i for all i if k>1
            start_1 <= end_1 if k==1
            end_i < start_j if i<j

        If the task is optional and not present, must return an empty list.

        Args:
            task: task if interest

        Returns:
            [(start_1, end_1), ..., (start_k, end_k)]

        """
        ...

    def get_nb_subtasks(self, task) -> int:
        """Get number of subasks required to perform the task."""
        return len(self.get_subtasks_intervals(task))

    def get_nb_preemptions(self, task) -> int:
        """Get number of times the task has been preempted.

        Null if the task is absent (no subtask interval).

        """
        return max(self.get_nb_subtasks(task) - 1, 0)

    def get_end_time(self, task: Task) -> int | AbsentValue:
        intervals = self.get_subtasks_intervals(task)
        if len(intervals) > 0:
            return intervals[-1][-1]
        else:
            return AbsentValue.ABSENT

    def get_start_time(self, task: Task) -> int | AbsentValue:
        intervals = self.get_subtasks_intervals(task)
        if len(intervals) > 0:
            return intervals[0][0]
        else:
            return AbsentValue.ABSENT

    def is_scheduled(self, task: Task) -> bool:
        return len(self.get_subtasks_intervals(task)) == 0

    def get_duration(self, task: Task) -> int | AbsentValue:
        intervals = self.get_subtasks_intervals(task)
        if len(intervals) > 0:
            return sum((end_i - start_i) for start_i, end_i in intervals)
        else:
            return AbsentValue.ABSENT

    def get_running_tasks(self, time: int) -> list[Task]:
        return [
            task
            for task in self.problem.tasks_list
            if self.is_present(task)
            and any(
                start_i <= time < end_i
                for start_i, end_i in self.get_subtasks_intervals(task)
            )
        ]

    def get_consolidated_subtasks_intervals(self, task: Task) -> list[tuple[int, int]]:
        """Get start and end times of each subtask, consolidated to follow expected hypotheses.

        Ensure that
        - If the task is optional and not present, the list is empty

        - We have
            start_i < end_i for all i if k>1
            start_1 <= end_1 if k==1
            end_i < start_j if i<j
          where the returned list is
            [(start_1, end_1), ..., (start_k, end_k)]
          with start_i, end_i being the start and end times of i-th subtask,
          and k being the number of subtasks (i.e. number of preemptions + 1).

        """
        if not self.is_present(task):
            return []
        else:
            return consolidate_subtasks_intervals(self.get_subtasks_intervals(task))

    def check_preemption(self) -> bool:
        """Check that preemption thresholds.

        - nb of preemptions <= nb max of preemptions
        - duration of each subtask >= min duration subtask

        nb of preemption is below threshold defined in problem."""
        for task in self.problem.tasks_list:
            subtask_durations = [
                (end - start) for start, end in self.get_subtasks_intervals(task)
            ]
            if len(subtask_durations) > self.problem.get_nb_max_subtasks(task):
                logger.debug(
                    f"Number of subtasks over max number allowed for task {task}."
                )
                return False
            if min(subtask_durations) < self.problem.get_min_duration_per_subtask(task):
                logger.debug(
                    f"Duration of some subtask below the minimum duration allowed for task {task}."
                )
                return False
        return True


def consolidate_subtasks_intervals(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Consolidate list of intervals to follow expected hypotheses.

    Merge intervals so that we return a list [(start_1, end_1), ..., (start_k, end_k)]
    with
        start_i < end_i for all i if k>1
        start_1 <= end_1 if k==1
        end_i < start_j if i<j

    If some intervals are reduced to a point (start == end) we removed them, except if there are only
    such intervals, in which case we return the first one, to keep the same overall start.

    """
    new_intervals = []
    if len(intervals) > 0:
        # sort by start
        intervals = sorted(intervals, key=lambda i: i[0])
        # loop on intervals to see if merge is necessary
        only_singletons = True
        start = 0
        end = 0
        for i, (start_i, end_i) in enumerate(intervals):
            # check time increasing
            if end_i < start_i:
                raise ValueError(f"end_i < start_i for {i}-th subtask.")
            # check if distinct interval
            elif start_i > end:
                # new interval: store previous one if not a singleton
                if start < end:
                    new_intervals.append((start, end))
                # init the next interval with current start, end
                start, end = start_i, end_i
            # check if current interval needs to be increased
            elif end_i > end:
                # merge previous subtask with current subtask
                end = end_i
        # Add last subtask interval if not a singleton
        if start < end:
            new_intervals.append((start, end))
        # No intervals added? -> only singletons, keep first one
        if len(new_intervals) == 0:
            new_intervals = [intervals[0]]

    return new_intervals
