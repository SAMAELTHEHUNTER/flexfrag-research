"""Bounded one-server Synergy resource decisions; speculative planning only.

Domain: two whole GPUs, 8 CPU cores, 400 native memory units, storage 200,
network 40; one GPU per job; SYNERGY_RANDOM placement. Not a shared-runner policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from flexfrag.policies.synergy_progress import SynergyRoundProgress

CAPACITY = (2.0, 8.0, 400.0, 200.0, 40.0)
FAIR_RESERVATION = (1.0, 4.0, 200.0, 100.0, 0.0)
ZERO = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SingleGPUJob:
    identifier: int
    cpu: float
    memory: float
    total_iterations: int = 20

    def __post_init__(self) -> None:
        if type(self.identifier) is not int:
            raise ValueError("job identifier must be an integer")
        for value in (self.cpu, self.memory):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "CPU and native memory demands must be positive finite"
                )
        if type(self.total_iterations) is not int or self.total_iterations <= 0:
            raise ValueError("total work must be a positive integer")

    @property
    def demand(self) -> tuple[float, ...]:
        return (1.0, self.cpu, self.memory, 50.0, 0.0)


@dataclass(frozen=True)
class _JobState:
    spec: SingleGPUJob
    progress: SynergyRoundProgress
    reservation: tuple[float, ...] = ZERO
    round_duration_s: float | None = None


class SingleServerSynergyPlan:
    """Select fitting demands, own fair fallback and a single peer's fair fallback.

    All allocations describe one speculative round. Progress rollback is never
    applied to a live shared-engine job. TUNE after a release is outside this
    domain: the native component's scheduling-list lifecycle needs its scheduler.
    """

    def __init__(self, jobs: list[SingleGPUJob]) -> None:
        if not jobs or len({j.identifier for j in jobs}) != len(jobs):
            raise ValueError("need nonempty uniquely identified jobs")
        self._states = {
            job.identifier: _JobState(
                job,
                SynergyRoundProgress(
                    total_iterations=job.total_iterations,
                    base_iteration_s=2,
                    speedup=2,
                ),
            )
            for job in jobs
        }
        self._released = False
        self.decisions: list[dict[str, Any]] = []

    def _free(self, states: dict[int, _JobState]) -> tuple[float, ...]:
        return tuple(
            capacity - sum(s.reservation[i] for s in states.values())
            for i, capacity in enumerate(CAPACITY)
        )

    def _fits(self, vector: tuple[float, ...], states: dict[int, _JobState]) -> bool:
        return all(
            free >= need for free, need in zip(self._free(states), vector, strict=True)
        )

    @staticmethod
    def _fair_switch(vector: tuple[float, ...]) -> bool:
        return any(
            demand > fair
            for demand, fair in zip(
                vector[:4],
                FAIR_RESERVATION[:4],
                strict=True,
            )
        )

    def allocate(
        self, identifier: int, duration_s: float, *, fair: bool, tune: bool
    ) -> bool:
        if type(fair) is not bool or type(tune) is not bool:
            raise ValueError("fair/tune must be explicit booleans")
        state = self._states[identifier]
        if state.reservation != ZERO:
            raise ValueError("incremental allocations are outside this domain")
        if tune and self._released:
            raise ValueError("TUNE after release needs native scheduler lifecycle")
        # Validate before making any change. An unsuccessful decision is atomic.
        state.progress.allocate_round(duration_s, fair=fair, speedup=2)
        candidates = dict(self._states)
        # Upstream TUNE passes an explicit demand_vec, overriding fair resources.
        requested = state.spec.demand if tune or not fair else FAIR_RESERVATION
        speedup = state.progress.speedup
        branch = "direct_demand" if tune or not fair else "proportional_fair"
        peers_adjusted = []
        if not self._fits(requested, candidates):
            if not tune:
                self.decisions.append(dict(job_id=identifier, branch="infeasible"))
                return False
            if self._free(candidates)[0] < 1:
                raise ValueError(
                    "TUNE needs a free GPU; scheduler admission is external"
                )
            if self._fair_switch(requested):
                requested = FAIR_RESERVATION
                speedup = 1
                branch = "own_fair"
            if not self._fits(requested, candidates):
                peers = [s for s in candidates.values() if s.reservation != ZERO]
                if len(peers) != 1:
                    raise ValueError("peer tuning requires exactly one resident job")
                peer = peers[0]
                if peer.round_duration_s != duration_s:
                    raise ValueError("peer tuning requires the same speculative round")
                peer_switch = self._fair_switch(peer.spec.demand)
                peer_vector = FAIR_RESERVATION if peer_switch else peer.spec.demand
                peer_progress = peer.progress.rollback_round().allocate_round(
                    duration_s,
                    fair=True,
                    speedup=1 if peer_switch else peer.progress.speedup,
                )
                candidates[peer.spec.identifier] = replace(
                    peer,
                    reservation=peer_vector,
                    progress=peer_progress,
                )
                if not self._fits(requested, candidates):
                    raise ValueError("native final-failure path is outside this domain")
                peers_adjusted.append(peer.spec.identifier)
                branch = "own_and_peer_fair" if branch == "own_fair" else "peer_fair"
        candidates[identifier] = replace(
            state,
            reservation=requested,
            round_duration_s=duration_s,
            progress=state.progress.allocate_round(
                duration_s, fair=fair, speedup=speedup
            ),
        )
        if any(free < 0 for free in self._free(candidates)):
            raise ValueError("planned reservations exceed fixed server capacities")
        self._states = candidates
        self.decisions.append(
            dict(job_id=identifier, branch=branch, adjusted_peer_ids=peers_adjusted)
        )
        return True

    def release(self, identifier: int) -> None:
        state = self._states[identifier]
        if state.reservation == ZERO:
            raise ValueError("cannot release an unallocated job")
        self._states[identifier] = replace(
            state,
            reservation=ZERO,
            progress=state.progress.release(),
            round_duration_s=None,
        )
        self._released = True

    def snapshot(self) -> dict[str, Any]:
        return dict(
            jobs=[
                dict(
                    **state.progress.snapshot(identifier),
                    allocation=list(state.reservation),
                )
                for identifier, state in self._states.items()
            ],
            available=list(self._free(self._states)),
        )


def replay_allocation_cases(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Run resource decisions from inputs only; no case-name dispatch or oracles."""
    rows = []
    for case in inputs["cases"]:
        plan = SingleServerSynergyPlan(
            [
                SingleGPUJob(
                    item["id"], item["cpu"], item["memory"], item["total_iterations"]
                )
                for item in case["jobs"]
            ]
        )
        states = []
        for action in case["actions"]:
            if action["operation"] == "allocate":
                if not plan.allocate(
                    action["job_id"],
                    action["time_s"],
                    fair=action["fair"],
                    tune=action["tune"],
                ):
                    raise ValueError("fixture expects a successful allocation")
            elif action["operation"] == "release":
                plan.release(action["job_id"])
            else:
                raise ValueError("unexpected action")
            states.append(plan.snapshot())
        rows.append(
            dict(case_id=case["case_id"], states=states, decisions=plan.decisions)
        )
    return rows
