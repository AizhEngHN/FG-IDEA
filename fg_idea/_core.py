"""Frozen FG-IDEA search and its original evaluation-accounting variants.

The five candidate types and NumPy elite binary tournament are shared.
Ranking and noncached slots consume FEs. The first slot and an identical
third-slot mutual proposal may reuse the same-task current parent ranking cost.
"""

import random

import numpy as np

from . import _operators as ICOs_Operators
from ._helpers import histogram_kl, numpy_elite_tournament
from ._individual import Individual


VARIANTS = ('SIDEA', 'SIDEA_noKT', 'SIDEA_fixed_mu', 'SIDEA_fixed_beta')


def run(evaluator, seed, population_size=100, variant='SIDEA', force_arm=None, reuse=True, boundary_fix=True, mutual_reuse=True, credit_mode="best_before"):
    """Run until every task uses its budget; evaluator owns all result logs.

    In reuse mode a batch prefix ends immediately at the final paid FE;
    the first slot and an exactly identical mutual third slot may reuse the
    same-generation parent ranking cost. With both switches off all slots
    count, matching K's prefix rule.
    Tasks exhausted during ranking receive no skill assignment. Partial
    batches use the original-size tournament with replacement; no extra
    search operator fills the final budget.
    """
    if credit_mode not in ('best_before', 'local_parent'): raise ValueError('unknown credit mode')
    if variant not in VARIANTS:
        raise ValueError('Unknown SIDEA variant: ' + str(variant))
    dim, n_tasks = int(evaluator.dim), int(evaluator.n_tasks)
    if n_tasks != 2 or dim < 2 or population_size < 1:
        raise ValueError('SIDEA requires two tasks, dim >= 2, population_size >= 1')
    total_budget = n_tasks * int(evaluator.budget_per_task)
    if total_budget <= 0:
        raise ValueError('Task evaluation budgets must be positive')
    np.random.seed(seed)
    random.seed(seed)
    population = [Individual(dim) for _ in range(population_size)]
    donor_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4A4445]))
    selector_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4B534C]))
    scores_s = np.zeros((n_tasks, 2)); scores_n = np.zeros((n_tasks, 2))
    archive = [[] for _ in range(n_tasks)]
    archive_insertions = np.zeros(n_tasks, dtype=int)
    source_s = np.zeros((n_tasks, 2)); source_n = np.zeros((n_tasks, 2))
    ledger = []; ledger_parent = []; ledger_trial = []; controller = []; reuse_batches = []; mechanism = []; ledger_credit_reference = []; ledger_credit_success = []
    if force_arm not in (None, 0, 1): raise ValueError('invalid forced arm')
    mu = np.full(n_tasks, np.nan)
    previous_diversity = np.full(n_tasks, np.nan)
    previous_best = np.full(n_tasks, np.inf)
    previous_progress = None
    generations = 0
    partial_batches = 0
    single_task_generations = 0
    transfer_attempts = valid_transfers = changed_r = mu_changes = 0
    kl_sum, kl_min, kl_max = 0., np.inf, -np.inf

    def evaluate(k, points):
        nonlocal partial_batches
        count = min(len(points), int(evaluator.remaining(k)))
        if count < len(points):
            partial_batches += 1
        if count == 0:
            return np.empty((0, dim)), np.empty(0)
        points = np.asarray(points[:count], dtype=float).reshape(count, dim)
        costs = np.asarray(evaluator.evaluate(k, points), dtype=float).reshape(-1)
        if costs.shape != (count,) or not np.isfinite(costs).all():
            raise ValueError('Evaluator returned invalid objective values')
        return points, costs

    while any(evaluator.remaining(k) > 0 for k in range(n_tasks)):
        vectors = np.asarray([ind.rnvec for ind in population]).reshape(
            population_size, dim)
        ranking_counts_before = np.asarray(evaluator.counts,dtype=int).copy()
        ranking_best_before = np.asarray(evaluator.best,dtype=float).copy()
        ranking_valid_count = np.zeros(n_tasks,dtype=int)
        costs = np.full((n_tasks, population_size), np.inf)
        ranks = np.full_like(costs, np.inf)
        for k in range(n_tasks):
            if evaluator.remaining(k) > 0:
                _, evaluated = evaluate(k, vectors)
                ranking_valid_count[k] = len(evaluated)
                costs[k, :len(evaluated)] = evaluated
                order = np.argsort(evaluated)
                ranks[k, order] = np.arange(1, len(evaluated) + 1)

        generations += 1
        active = [k for k in range(n_tasks) if evaluator.remaining(k) > 0]
        if not active:
            mechanism.append(dict(generation=generations, active=np.zeros(n_tasks,dtype=bool), group_sizes=np.zeros(n_tasks,dtype=int), ranking_counts=np.asarray(evaluator.counts,dtype=int).copy(), ranking_counts_before=ranking_counts_before.copy(), ranking_best_before=ranking_best_before.copy(), ranking_vectors=vectors.copy(), ranking_costs=costs.copy(), ranking_valid_count=ranking_valid_count.copy(), progress=1.0, mu_before=mu.copy(), mu_after=mu.copy(), div_centered=np.full(n_tasks,np.nan), div_flat=np.full(n_tasks,np.nan), div_used=np.full(n_tasks,np.nan), mu_kept=np.zeros(n_tasks,dtype=bool), r=np.zeros(n_tasks), r_kt=np.zeros(n_tasks), improved=np.asarray(evaluator.best)<previous_best, current_best=np.asarray(evaluator.best,dtype=float).copy(), previous_best=previous_best.copy(), previous_diversity=previous_diversity.copy(), previous_progress=np.nan if previous_progress is None else previous_progress))
            break
        if len(active) == 1:
            single_task_generations += 1
        progress = 1 - sum(evaluator.remaining(k) for k in range(n_tasks)) / total_budget
        beta = 0.9 if variant == 'SIDEA_fixed_beta' else 0.9 * (1 - progress)
        current_best = np.asarray(evaluator.best, dtype=float).copy()
        improved = current_best < previous_best
        p_best = np.asarray(evaluator.best_vectors, dtype=float).reshape(
            n_tasks, dim).copy()

        subpop = [[] for _ in range(n_tasks)]
        parent_costs = [[] for _ in range(n_tasks)]
        for i, individual in enumerate(population):
            individual.factorial_costs = costs[:, i].tolist()
            individual.factorial_ranks = ranks[:, i].tolist()
            individual.scalar_fitness = 1 / np.min(ranks[active, i])
            tied = np.array(active)[ranks[active, i] == np.min(ranks[active, i])]
            individual.skill_factor = int(np.random.choice(tied)
                                          if len(tied) > 1 else tied[0])
            subpop[individual.skill_factor].append(individual.rnvec)
            parent_costs[individual.skill_factor].append(costs[individual.skill_factor, i])

        diversity = np.full(n_tasks, np.nan)
        flat_diversity = np.full(n_tasks, np.nan); centered_diversity = np.full(n_tasks, np.nan)
        mu_before = mu.copy(); mu_kept = np.zeros(n_tasks, dtype=bool)
        r = np.zeros(n_tasks)
        for k in active:
            if not subpop[k]:
                continue
            flat_diversity[k] = float(np.std(subpop[k]))
            centered_diversity[k] = float(np.sqrt(np.mean(np.var(np.asarray(subpop[k],dtype=float).reshape(-1,dim),axis=0,ddof=0))))
            diversity[k] = flat_diversity[k]
            initial_mu = float(np.tanh(diversity[k]))
            old_mu = mu[k]
            if np.isnan(mu[k]):
                mu[k] = initial_mu
            elif variant != 'SIDEA_fixed_mu':
                # Preserve the original two-generation initialization.
                keep_mu = (generations > 2 and
                           np.isfinite(previous_diversity[k]) and
                           (improved[k] or diversity[k] / progress <=
                            previous_diversity[k] / previous_progress))
                mu_kept[k] = keep_mu
                if not keep_mu:
                    mu[k] = initial_mu
            mu_changes += int(np.isfinite(old_mu) and mu[k] != old_mu)
            r[k] = round(mu[k] * (1 - progress) * dim / 4)

        r_kt = r.copy()
        if variant != 'SIDEA_noKT' and len(active) == 2:
            for k in active:
                other = 1 - k
                transfer_attempts += 1
                kl = histogram_kl(subpop[k], subpop[other], dim)
                if kl is not None:
                    valid_transfers += 1
                    kl_sum += kl
                    kl_min, kl_max = min(kl_min, kl), max(kl_max, kl)
                    weight = 1 / (kl + 1)
                    r_kt[k] = round((1 - weight) * r[k] + weight * r[other])
                    changed_r += int(r_kt[k] != r[k])

        mechanism.append(dict(generation=generations, active=np.asarray([k in active for k in range(n_tasks)],dtype=bool), group_sizes=np.asarray([len(x) for x in subpop],dtype=int), ranking_counts=np.asarray(evaluator.counts,dtype=int).copy(), ranking_counts_before=ranking_counts_before.copy(), ranking_best_before=ranking_best_before.copy(), ranking_vectors=vectors.copy(), ranking_costs=costs.copy(), ranking_valid_count=ranking_valid_count.copy(), progress=progress, mu_before=mu_before, mu_after=mu.copy(), div_centered=centered_diversity, div_flat=flat_diversity, div_used=diversity.copy(), mu_kept=mu_kept, r=r.copy(), r_kt=r_kt.copy(), improved=improved.copy(), current_best=current_best.copy(), previous_best=previous_best.copy(), previous_diversity=previous_diversity.copy(), previous_progress=np.nan if previous_progress is None else previous_progress))
        new_population = []
        for k in active:
            number = len(subpop[k])
            if number == 0:
                continue
            candidates = []
            before_s = scores_s[k].copy(); before_n = scores_n[k].copy()
            q = (before_s + 1) / (before_n + 2)
            p_diff = float(.1 + .8 * q[1] / (q[0] + q[1]))
            source_q = (source_s[k] + 1) / (source_n[k] + 2)
            p_archive = float(.1 + .8 * source_q[1] / source_q.sum())
            donor_sources = []
            arms = []; changed = []; proposals = []; intrication_events = []; intrication_before = []; intrication_after = []
            for parent_index, parent in enumerate(subpop[k]):
                # Preserve the original discarded slot's random draws.
                # Its actual evaluation is replaced, not added.
                # Operator order matters: I and M precede this call below.
                first = np.asarray(parent).reshape(-1)
                intrication, events, state_before, state_after = intrication_with_log(parent, dim, 10, boundary_fix)
                intrication_events.append(events); intrication_before.append(state_before); intrication_after.append(state_after)
                mutual = ICOs_Operators.Mutual_Operator(parent, dim, r_kt[k])
                mt, diff, donor_source = _both(parent, parent_index, subpop[k], p_best[k], dim, r_kt[k], donor_rng, archive[k], p_archive)
                donor_sources.append(donor_source)
                arm = int(selector_rng.random() < p_diff) if force_arm is None else force_arm
                proposal = (mt, diff)[arm]
                arms.append(arm); proposals.append(np.asarray(proposal).reshape(-1).copy())
                active_dim = int(evaluator.tasks[k].dim)
                changed.append(not np.array_equal(proposals[-1][:active_dim], first[:active_dim]))
                candidates.extend([
                    first, intrication, mutual, proposal,
                    ICOs_Operators.env_factor(
                        ICOs_Operators.Turnover_Operator(parent, dim),
                        p_best[k], beta, -1, 1),
                ])
            candidates = np.asarray(candidates).reshape(5 * number, dim)
            fe_before = int(evaluator.counts[k])
            if not reuse and not mutual_reuse:
                evaluated_points, evaluated_costs = evaluate(k, candidates)
                cache_kind = np.zeros(len(evaluated_costs), dtype=np.int8)
            else:
                remaining = int(evaluator.remaining(k)); paid = 0; prefix = 0; kinds = []
                for slot in range(len(candidates)):
                    i = slot // 5
                    if reuse and slot % 5 == 0:
                        kind = 1
                    elif mutual_reuse and slot % 5 == 2 and np.array_equal(candidates[slot], np.asarray(subpop[k][i]).reshape(-1)):
                        kind = 2
                    else:
                        kind = 0
                    kinds.append(kind)
                    if kind == 0: paid += 1
                    prefix += 1
                    if paid == remaining: break
                if prefix < len(candidates): partial_batches += 1
                evaluated_points = candidates[:prefix].copy()
                cache_kind = np.asarray(kinds,dtype=np.int8)
                evaluated_costs = np.empty(prefix, dtype=float)
                cache_mask = cache_kind != 0
                evaluated_costs[cache_mask] = np.asarray(parent_costs[k], dtype=float)[np.flatnonzero(cache_mask) // 5]
                paid_points = evaluated_points[~cache_mask]
                if len(paid_points):
                    paid_costs = np.asarray(evaluator.evaluate(k, paid_points), dtype=float).reshape(-1)
                    if paid_costs.shape != (len(paid_points),) or not np.isfinite(paid_costs).all(): raise ValueError('invalid paid costs')
                    evaluated_costs[~cache_mask] = paid_costs
                if not np.isfinite(evaluated_costs).all(): raise ValueError('invalid cached costs')
            cache_mask = cache_kind != 0
            cache_source_parent = np.where(cache_mask, np.arange(len(cache_kind)) // 5, -1).astype(np.int64)
            fe_after = int(evaluator.counts[k])
            attempts = np.zeros(2, dtype=int); successes = np.zeros(2, dtype=int); credit_successes = np.zeros(2, dtype=int); reference = float(current_best[k])
            selected_counts = np.bincount(arms, minlength=2)
            source_attempts = np.zeros(2, dtype=int); source_credits = np.zeros(2, dtype=int)
            for i, arm in enumerate(arms):
                slot = 5 * i + 3
                if slot >= len(evaluated_costs): continue
                parent_f = float(parent_costs[k][i]); trial_f = float(evaluated_costs[slot])
                success = bool(changed[i] and trial_f < parent_f)
                credit_success = bool(changed[i] and trial_f < (reference if credit_mode == 'best_before' else parent_f))
                attempts[arm] += 1; successes[arm] += int(success); credit_successes[arm] += int(credit_success)
                if arm == 1 and donor_sources[i] >= 0:
                    source_attempts[donor_sources[i]] += 1; source_credits[donor_sources[i]] += int(credit_success)
                ledger_credit_reference.append(reference); ledger_credit_success.append(credit_success)
                ledger.append((generations, k, arm, parent_f, trial_f, changed[i], slot))
                ledger_parent.append(np.asarray(subpop[k][i]).reshape(-1).copy()); ledger_trial.append(proposals[i])
            if attempts.sum():
                scores_s[k] = .9 * scores_s[k] + credit_successes
                scores_n[k] = .9 * scores_n[k] + attempts
            if source_attempts.sum():
                source_s[k] = .9 * source_s[k] + source_credits
                source_n[k] = .9 * source_n[k] + source_attempts
            controller.append(dict(source_p_archive=p_archive, source_attempts=source_attempts.tolist(), source_credits=source_credits.tolist(), generation=generations, task=k, before_s=before_s.tolist(), before_n=before_n.tolist(), p_diff=p_diff, evaluated_candidates=len(evaluated_costs), arms=arms, selected=selected_counts.tolist(), evaluated=attempts.tolist(), successes=successes.tolist(), local_successes=successes.tolist(), credit_reference=reference, credit_successes=credit_successes.tolist(), after_s=scores_s[k].tolist(), after_n=scores_n[k].tolist()))
            rng_before = np.random.get_state()
            selected = numpy_elite_tournament(evaluated_costs, number)
            # Archive evaluated parents whose own parent slot was not selected.
            # Random-survivor cap is one original population; never transfer archives across tasks.
            chosen_slots = set(np.asarray(selected, dtype=int).tolist())
            for i in range(number):
                if 5 * i < len(evaluated_costs) and 5 * i not in chosen_slots:
                    archive[k].append(np.asarray(subpop[k][i], dtype=float).reshape(-1).copy())
                    archive_insertions[k] += 1
            if len(archive[k]) > population_size:
                # Keep the latest half and draw the remainder from older entries.
                recent = (population_size + 1) // 2
                older = archive[k][:-recent]
                retained = donor_rng.choice(len(older), size=population_size-recent, replace=False)
                archive[k] = [older[int(j)] for j in sorted(retained)] + archive[k][-recent:]
            rng_after = np.random.get_state()
            reuse_batches.append(dict(generation=generations, task=k, parents=np.asarray(subpop[k],dtype=float).reshape(number,dim).copy(), parent_f=np.asarray(parent_costs[k],dtype=float).copy(), candidates=candidates.copy(), costs=evaluated_costs.copy(), cache_mask=cache_mask.copy(), cache_kind=cache_kind.copy(), cache_source_parent=cache_source_parent.copy(), fe_before=fe_before, fe_after=fe_after, selected=np.asarray(selected,dtype=int).copy(), rng_before=rng_before, rng_after=rng_after, intrication_events=intrication_events, intrication_before=intrication_before, intrication_after=intrication_after))
            new_population.extend(evaluated_points[selected])

        if len(new_population) != population_size:
            raise RuntimeError('SIDEA selection changed the population size')
        for individual, vector in zip(population, new_population):
            individual.rnvec = np.asarray(vector).reshape(1, dim).copy()
        previous_best = current_best
        previous_diversity = diversity
        previous_progress = progress

    evaluator.mechanism = mechanism
    evaluator.ledger_credit_reference = ledger_credit_reference
    evaluator.ledger_credit_success = ledger_credit_success
    evaluator.reuse_batches = reuse_batches
    evaluator.adaptive_ledger = ledger
    evaluator.adaptive_controller = controller
    evaluator.adaptive_ledger_parent = ledger_parent
    evaluator.adaptive_ledger_trial = ledger_trial
    return {'generations': generations, 'variant': variant, 'credit_mode': credit_mode,
            'selector': 'numpy_binary_tournament_with_forced_best',
            'archive_policy': 'same-task evaluated parent slot not selected; recent half plus random older half; cap population_size',
            'archive_insertions': archive_insertions.tolist(),
            'archive_final_sizes': [len(x) for x in archive],
            'time_schedule': 'fraction_of_total_task_FE_budget_consumed',
            'partial_batches': partial_batches,
            'single_task_generations': single_task_generations,
            'diagnostics': {'transfer_attempts': transfer_attempts,
                            'valid_directional_transfers': valid_transfers,
                            'r_kt_differs_from_r': changed_r,
                            'r_change_fraction_of_valid_transfers': changed_r / valid_transfers if valid_transfers else 0.,
                            'kl_mean': kl_sum / valid_transfers if valid_transfers else None,
                            'kl_min': float(kl_min) if valid_transfers else None,
                            'kl_max': float(kl_max) if valid_transfers else None,
                            'effective_mu_changes_excluding_initialization': mu_changes},
            'tail_handling': ('reuse_enabled_slots; stop_immediately_after_final_paid_FE; exhausted_tasks_receive_no_skill' if (reuse or mutual_reuse) else 'truncate_batch_prefix; exhausted_tasks_receive_no_skill')}


def intrication_with_log(parent, dim, mum, boundary_fix=True):
    """Original RNG schedule; only the negative-side distance changes."""
    p = np.reshape(parent, -1); result = np.copy(p); events = []; state_before = np.random.get_state()
    for i in range(dim):
        if np.random.uniform() < (1 / dim):
            u = np.random.uniform(); events.append((i, float(u)))
            if u <= 0.5:
                delta = (2 * u) ** (1 / (1 + mum)) - 1
                result[i] = p[i] + delta * (p[i] + 1 if boundary_fix else p[i])
            else:
                delta = 1 - (2 * (1 - u)) ** (1 / (1 + mum))
                result[i] = p[i] + delta * (1 - p[i])
    return result, events, state_before, np.random.get_state()


def _both(parent, index, subpopulation, best, dim, r, rng, archive, p_archive):
    mt = ICOs_Operators.Mutual_Operator(ICOs_Operators.Turnover_Operator(parent, dim), dim, r)
    x = np.asarray(parent).reshape(-1)
    if len(subpopulation) < 3:
        return mt, x.copy(), -1
    eligible = np.delete(np.arange(len(subpopulation)), index)
    source = -1
    if not archive:
        a, b = rng.choice(eligible, size=2, replace=False)
        donor_b = np.asarray(subpopulation[b]).reshape(-1)
    else:
        a = int(rng.choice(eligible))
        rest = eligible[eligible != a]
        # Same probability for the current population and historical archive.
        if rng.random() < p_archive:
            source = 1
            donor_b = archive[int(rng.integers(len(archive)))]
        else:
            source = 0
            donor_b = np.asarray(subpopulation[int(rng.choice(rest))]).reshape(-1)
    return mt, np.clip(x + 0.5 * (best - x) + 0.5 * (np.asarray(subpopulation[a]).reshape(-1) - donor_b), -1, 1), source
