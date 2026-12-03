# Plan: a propose–probe–compose loop for TimeLine

Adapted from *Harness²: Recursive Agent Harnessing for an Open World* (Xu et al., Google Cloud AI Research and
Northwestern, [arXiv:2610.14224](https://arxiv.org/abs/2610.14224), 9 October 2026; code at
[google-research/harness2](https://github.com/google-research/harness2)).

## What the paper does

- The model's weights stay frozen. Only its **harness** changes: system prompt, guardrails, memory, skills, tool
  guidance, scripts, subagents and a middleware plugin.
- **Propose:** run the current harness on a task, then write two candidate edits, one general and one specific to the
  domain. **Probe:** run each candidate on the same task and compare. **Compose:** merge what the evidence supports,
  or keep the current harness.
- **No verifier.** Candidates are judged by comparing behaviour and outputs, and a model picks among results. The
  authors say an adopted change is not verified to be correct.
- **Reported results:** single-step gains up to about 11.5 points on WorkBuddy-Bench and 11.8 on LAB; running k=5
  branches in parallel adds about 3–7 more. Means and standard deviations over three runs.
- **Stated limits:** extra inference cost, noise from run-to-run variation and shared model biases, and a warning to
  block network access so benchmark answers cannot be fetched.

(The paper's second half was read only through a summary, so the ablation figures and limitation details are less
certain than the main results.)

## How TimeLine differs, and why that helps

TimeLine has what the paper lacks: **verifiers**. Units, numerical factors, derivations, repeats, text against
calculation and the calculators themselves give a mechanical score. So a change can be accepted because it measurably
reduces mistakes, not because a model prefers it.

## The loop

| Step | In TimeLine |
|---|---|
| Editable harness | One text block of writer guidance, appended to the journal prompt. Capped in length. |
| **Never editable** | The checks, calculators, verdicts, the ladder, the case file's fixed answer, the benchmark answer keys, any code. |
| Propose | On probe situations, collect the mistakes the checks found. A model of a different family from the writer proposes two edits: a general one and a physics-specific one. |
| Probe | Current harness and both candidates write on the **same** situations, each twice (the writer is random). Raw drafts only, so the harness's own effect is measured, not the fix step's. |
| Compose | A model merges the edits whose mistakes fell, or proposes keeping the current harness. |
| Accept | On **held-out** situations: mean mistakes must fall by more than noise (paired bootstrap, 95 % interval above zero), no kind of mistake may rise clearly, and the checker's agreement must not fall. |
| Adopt | Shown to you as a text diff with the numbers. Nothing enters the live lab without your approval. |

## Guards against fooling ourselves

1. **The easy cheat.** A writer can score zero mistakes by writing no idea. An entry with `idea: none`, no formula on
   a track that needs one, or no calculation counts as a failure, not a success.
2. **Split by time.** Probe situations come from older journal entries, held-out ones from newer entries. Held-out
   results never feed the proposer.
3. **No leaks.** The hidden-answer benchmark never enters the loop. It is run separately before and after an adopted
   change, as an outside check.
4. **Same budget per candidate**, same model versions, recorded with every prompt and answer.
5. **Rollback.** Every adopted harness is a saved version; one command restores the previous one.

## Cost per round

| Part | Calls |
|---|---|
| Probe: 15 situations × 3 harnesses × 2 repeats | 90 |
| Held-out: 25 situations × 2 harnesses × 2 repeats | 100 |
| Propose and compose | 3 |
| Checker agreement on held-out | 50 |
| **Total** | **about 245** |

The free Groq tier is shared with the lab, so expect most of a day per round with the lab paused. Start with one
round (k = 1). Parallel branches (k > 1) only if a round shows a real effect.

## Build order

1. `harness_loop.py`, reusing `ablation.py` for sampling, scoring and resumable storage.
2. The failure rules in guard 1, with tests.
3. A fake-model test of one full round, including a candidate that "cheats" by writing no idea and is rejected.
4. A dry run on 3 situations, then one real round.

## For the thesis

A fifth research question: *Can a harness-improvement loop with mechanical verifiers reduce a language model's errors
on unseen situations?* The comparison with the paper is direct: they judge candidates without a verifier, TimeLine
with one. A round that finds no improvement is still a result.
