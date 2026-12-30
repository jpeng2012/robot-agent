# DDCE: final research report

2026-12-24. **Accepted by the user the same day; DDCE is closed** ([closure record](DDCE_CLOSURE_RECORD.md)). For researchers who have not followed the project. DDCE ran in December 2026 as milestone M10 of the SCALE001 programme, in simulation only. Evidence for every statement: [index](DDCE_EVIDENCE_INDEX.md).

## Summary

**The question.** Can a robot system find out by itself that it lacks an ability, acquire that ability, check it, keep it and use it again?

**The answer in short.** Parts of this work. The whole does not exist yet, and we did not build it.

**Final classification:** "Valid negative on the final acquisition-decision hypothesis, with a positive demonstration of bounded action-space extension. The original autonomous capability-acquisition hypothesis remains untested."

| | |
|---|---|
| **Shown** | A coding agent can write a working robot program in one paid session ($1.2 to $2.6), and small executable fixes for stuck situations |
| **Shown** | A fix can be judged by running it from the exactly restored moment at which the robot got stuck |
| **Shown on four cases** | What looked like missing abilities were not: the arm's posture or the planner's rough picture of the hand was at fault |
| **Shown on three chosen scenes, for one declared family of grasps** | Cases exist in which an action is really missing, and adding it solves them. "Missing" means: no *symmetric* grasp of the declared family fits with the fingers open to 40 or to 39 mm each. Other kinds of grasp were not excluded |
| **Valid negative, at a ceiling** | Making an agent diagnose first did not improve its decision whether to acquire. The agent asked directly made **zero acquisition-decision errors on the 13 adjudicated cases, in all five sessions**, so nothing could be better. Three further cases remain unadjudicated |
| **Not shown** | That stored knowledge helps later; that agent-written programs beat a plain search on new cases; that a whole system reliably improves |

**What must be said here and not in an appendix:**
- **The full autonomous cycle never ran.** People chose the targets, set the scores and decided what to keep.
- **Two hypotheses must not be confused.** The *founding* one, that growing a working skill in small steps beats asking an agent directly, was set aside early and **never tested**. The *final* one, that diagnosing first improves the decision whether to acquire, was tested in ATT4-P3 and is the one with the negative result. That result says nothing about the founding one.
- **Six outcomes of the last experiment were never run.** They cannot change any of its registered primary comparisons. They can change secondary readings, such as which remedy was right.
- **No capability was promoted** in this milestone, and none was shown to help a later task.
- **One simulator, few cases,** most of them known to us before the deciding experiment.

## 1. What was asked, and how it changed

| When | Aim |
|---|---|
| 8 December | *Difference-driven capability expansion:* grow a working skill step by step towards harder versions of a task |
| 10 December | wider: "an end-to-end framework for autonomous capability acquisition, verification, reuse and expansion", from basic reusable mechanisms |
| 18 December | after several negative results: judge remedies by *running* them, not by arguing about causes |
| 22 December | the question that was left: *should anything be acquired at all?* Fixed end after the experiment called ATT4-P3 |

Figure 1 is the intended cycle. It also shows who did each step in the end.

```mermaid
flowchart LR
  A[Robot gets stuck<br/>detected by the trusted scorer] --> B[Name the cause<br/>people; agents on prepared pages]
  B --> C{Is an ability<br/>really missing?}
  C -->|no| D[Repair with<br/>existing actions<br/>shown: 6 cases]
  C -->|yes| E[Acquire<br/>agent: programs<br/>people: the one missing action]
  E --> F[Verify<br/>trusted scorer]
  F --> G[Keep, promote<br/>not done in M10]
  G --> H[Reuse<br/>no benefit shown]
  H -.never closed.-> A
```

**Three levels of remedy** are kept apart in this report:
1. **Repair** of a plan, a model or access, with existing actions.
2. **A new action** on top of existing controllers.
3. **A newly learned skill.** Never attempted in the last stages, and not required for closing.

## 2. How we tested

**Matched-state testing** (Figure 2). When the robot gets stuck, the whole simulator state is captured. Every remedy starts from exactly that state, three times, next to a branch that simply carries on. A remedy counts only if it completes goals in every repeat and its control does not.

```mermaid
flowchart LR
  S[Stuck moment<br/>captured] --> R{{Restored exactly<br/>checked before each run}}
  R --> C0[carry on]
  R --> C1[existing remedies]
  R --> C2[new remedy]
  C0 & C1 & C2 --> V[Judged on the recorded path,<br/>not on success flags]
```

**What the robot knows and what only the simulator knows** are stored apart. Truth may judge a result; it may never choose an action.

**Every paid or simulated run in the late stages** had a protocol fixed beforehand and an authorization that could be used once. Most were also reviewed by another model (Neon or Codex) before the run. A run stops at the first safety incident. An infrastructure fault is not a scientific result.

**A diagnosis order for gaps:** look again; correct the internal model; search further; check the controller; bring the robot back to an ordinary state. Only if all that fails *and* a hand-made version works is an ability called missing. A failed search never proves that something is impossible.

## 3. Results

### 3.1 Acquiring programs (stacking, switch, microwave)

| Task | Before | After | Reading |
|---|---|---|---|
| Stacking, unseen situations | 7 of 22 | **21 of 22** | the program generalizes to new scenes of the same task |
| Stacking, whole task | 35 of 40 | 36 of 40 | no measurable gain for the system |
| Turning a switch, whole task | 29 of 40 | 34 of 40 (p 0.06) | not distinguishable |
| Microwave door | 3 of 12 | 6 to 9 of 12 | on the cases the agent worked on |
| Handing a block over, then back to the base policy | – | failed | the policy failed after every hand-back |
| Peg insertion, recovery | – | two safety halts | nothing acquired |

One session per task. How much sessions differ is unknown.

### 3.2 Reusing knowledge

- Agents used outside or stored knowledge when told it was there. In three studies (E2 to E4) and one cumulative session (K1) **no benefit was measured**.
- **K1:** the agent first ran a stored program unchanged (9 of 12), then copied and changed it (8, then 9 of 12). One session without a control. An independent review at the end of the project confirmed this with small corrections ([K1 corrections](../cumulative/K1_CORRECTIONS.md)).

### 3.3 Diagnosing and choosing remedies

| Study | Question | Result |
|---|---|---|
| **ATT1** | Can causes be named from the records? | Faults of the test machinery: 14 of 14. Task failures: only 20 of 82. Missing abilities: 0 of 5 |
| **ATT2** | Does looking and probing more give better choices? | No: +0.03, interval −0.18 to +0.23, against simple passive rules |
| **ATT2-D2** | Does running each fix from the same state tell more? | The method works. At 5 of 13 stuck moments some fix helped every time; at 6 there was **no fix to try** |
| **ATT3-P1a** | Can a plain wider search supply fixes? | Yes, for 7 of 20 cases beyond the existing ones |

So the bottleneck was not choosing between fixes but having one.

### 3.4 Agents writing fixes (ATT3-P1b)

Four paid sessions wrote planner extensions, tested against seven alternatives.
- **Known cases:** every session solved 5 of 15 that the existing library does not. Two of these no alternative solved.
- **New cases:** one case more than the best alternative in three sessions, none in the fourth; and that case hung on one repeat.
- **Partial progress on new cases: worse than a plain wider search** (18 to 21 goals gained, against 35).
- Of nine revisions after feedback, one gave a repeatable gain.
- A finer plain search would probably have found the same solutions. We did not run one.

### 3.5 Were the missing abilities missing? (ATT4-P1, P2A)

Agents and our own analysis had proposed new actions for stuck cases. We wrote two by hand and tested the claim itself.

| Cases | Looked like | Was | Solved by |
|---|---|---|---|
| D03, U10 | a missing motion | the arm's resting posture broke the planner's own joint rule | raising the arm first, 3 of 3 |
| D04, D08 | a hand too wide | the planner's rough rectangle for the hand | an accurate hand shape, fully open, 3 of 3 |

**None of the four needed a new ability.** An agent paid to write a narrow grasp for D04 would have been credited with a skill the robot did not need.

### 3.6 Does a missing action exist? (ATT4-P2B)

Cubes 16 mm wide in narrow holders. For each scene we first proved that no open hand of the usual kind of grasp fits, then tried a grasp with the fingers held partly open.

- **Attempt 1: UNSAFE, no answer.** An arm's starting posture touched a cabinet. Nothing had moved. It is reported separately and never merged with attempt 2.
- **Attempt 2: positive.** In 3 of 4 scenes the open hand is excluded, existing actions fail 3 of 3, and the held partial opening succeeds 3 of 3. The rule asked for 3 of 4, so there was none to spare. The fourth scene stayed undecided and is not counted.
- **Controls behaved:** where moving blocks aside or an open hand suffices, the test said so.
- **Narrow meaning:** symmetric open hands of the declared grasp family at 40 and 39 mm per finger; scenes chosen to be of this kind; an action written by us, not by an agent, and nothing learned. It shows that such cases exist, not how often.

### 3.7 Does diagnosing first improve the decision? (ATT4-P3)

A language model saw one page per stuck case and decided once: which existing remedy, a new action, or stop. What each choice leads to was already on record. 16 cases: 10 where a new action is needless, 3 where it is needed, 3 open. Five sessions each.

| | Needless requests, of 10 | Missed, of 3 | Right remedy, of 13 | Task completed, of 16 | Output tokens per decision |
|---|---|---|---|---|---|
| **B** direct | 0 | 0 | 11 | 12 | 627 |
| **B+** with five measurements | 0 | 0 | 12 to 13 | 13 to 14 | 415 |
| **C** with measurements and a written diagnosis | 0 | 0 | 13 | 14 | 953 |
| **Fixed rule**, no language model | 1 | 0 | 9 | 10 | – |

- **Registered result: valid negative.** C is no better than B; neither are B+ against B or C against B+.
- **It is a ceiling, not evidence against diagnosis.** On the 13 adjudicated cases the direct agent left no room for improvement. A harder panel could have answered the question; this one could not.
- **C beat the fixed rule** in 5 of 5 sessions, through one and the same case. B did as well there, so this is not a merit of the diagnosis.
- **Among existing remedies** the measurements led to a proven better choice in one case. A second case is unsettled, because the direct agent's choice there was never run. In one open case measurements went with more requests for a new action.
- **Six missing outcomes** cannot change the four registered comparisons, however they would have turned out. They could remove C's lead over B+ in the right remedy.
- **Observed only: B+ wrote the least.** 415 output tokens per decision, against 627 for B (34% fewer) and 953 for C. This was not a registered comparison. It is one model on these pages, and no claim that measurements make agents cheaper.
- **Independent audit (Neon):** every number confirmed; the wording corrected in some places.
- **All 16 cases were known to us.** The three needed ones are nearly the same scene.

## 4. Negative and uncomfortable findings

- **We never tested our founding idea.** What replaced it is a narrower question.
- **A plain search did better than agent-written programs** in partial progress on new cases.
- **Our own fixed rule was worse than a language model reading one page.** We had expected the rule to do about as well.
- **The last experiment could not have shown a benefit.** The reviewer had warned that the pages might be too informative. We ran it knowing that, as registered.
- **Robots could not check their own results** in general: it worked for stacking, not for doors, after four studies.
- **Checking programs were wrong too.** An audit found two faults in the one that judged P2B. They affected four side trials and no verdict.
- **An unsafe start posture** went unnoticed because nobody had compared start postures with the kitchen.
- **Much of the effort went into the test machinery.** Several launches ended for technical reasons before measuring anything ([lessons](CLOSURE_ENGINEERING_LESSONS.md)).

## 5. What is new, and what is not

Prior work was checked once more on 24 December with three searches and a reading of the closest papers. A small search cannot prove that something is new.

| Idea | Status |
|---|---|
| Agents that write or improve robot skills | known: [ASPIRE](https://arxiv.org/abs/2607.00272), [InSight](https://arxiv.org/abs/2606.24884), [RoboRSI](https://arxiv.org/abs/2610.12424) |
| Judging a proposed correction by re-running it from the same restored state | **known:** [MAGMA-GEN](https://arxiv.org/abs/2609.20056) restores the simulator to the earlier state and keeps a correction only if it helps there; [executed counterfactuals](https://arxiv.org/abs/2611.05650) argues for it in general. We came to it on our own and can claim no priority |
| Diagnosing failures before changing something | known: [Skeptic](https://arxiv.org/abs/2611.33560), [diagnosis-guided recovery](https://arxiv.org/abs/2611.04226), [F4R](https://arxiv.org/abs/2609.35575) |
| Giving an agent the hidden cause helps it recover | known: [LEAF](https://arxiv.org/abs/2611.36670). There the cause was supplied by the experimenters |

**What we did not find elsewhere,** in the few papers read:
1. **Testing the claim that an ability is missing** by running its cheaper explanations first, and counting *needless* and *missed* acquisitions as separate results.
2. **A worked example with both kinds of case:** four apparent gaps that were none, three real ones, with matched controls and a geometric exclusion.

These are small, exemplary contributions. We do not claim a general method that has been shown to work better.

## 6. Limits

- **One simulator** (RoboCasa), one arm, mostly one kitchen. No real robot.
- **Few cases, chosen by us.** Repeats from one state show repeatability, not a success rate.
- **Exposed panels.** In P3 all 16 cases and their outcomes were known when we wrote the pages, the rule and the list of choices.
- **Our own list of causes.** An unknown kind of failure would not be recognized.
- **Agents saw prepared pages.** Gathering those facts was our work, not theirs.
- **P2B used true positions plus added errors,** not camera estimates.
- **One model family per study.** Reviews came from other models, not from people outside the project.

## 7. What can be reused

| Part | Used in |
|---|---|
| Exact capture and restoration of a state; matched branches | ATT2-D2, ATT3, ATT4 |
| A watch on every control step; a check of every start posture | ATT4 |
| A path recorder, and judging from recorded paths | ATT4-P1, P2B |
| Gap record with tested, refuted, inconclusive and untested causes | ATT4 |
| Agent sandbox, request ledger with hard caps | ATT3, ATT4-P3 |
| Outcome tables with declared missing values; pages without outcomes | ATT4-P3 |
| Single-use authorizations and preflight | everywhere |

The same parts with files and interfaces: [component list](DDCE_COMPONENTS.md). They are research code, most of it tied to this simulator.

## 8. Open questions

Possibilities for later. None is an active stage, and none is authorized.
1. **Does diagnosis help when the direct agent does make mistakes?** This needs cases that are new, harder, and where the agent must gather the facts itself.
2. **Does growing a skill in small steps beat asking directly?** The founding hypothesis.
3. **Can a kept capability help a later task,** measured against a control?
4. **The hand's own reading.** In P2B, the same skill on the same eight cubes was verified 8 of 8 when shown an open hand, and only 1 or 2 of 8 when shown a narrow one, though the cube arrived in 14 of those 16 trials. (Two faults of the checking program corrected, it is 5 of 16 instead of 3.) Is the reading outside what the skill was trained on, and how should a check tell a worse motion from a different one?
5. **Plans that adapt** when the scene changes while they run.
6. **Agent RL** is a separate decision after closure.

## 9. Cost of the last stages

| | GPU-worker-hours | Paid model use |
|---|---|---|
| ATT2 development run and D2 | 2.20 and 0.32 | $0 |
| ATT3-P1a | 0.62 | $0 |
| ATT3-P1b, core run | 5.48 | $16.78 with the interrupted first attempt |
| ATT4-P1, P2A, P2B attempt 2 | 0.67, 0.11, 0.27 | $0 |
| ATT4-P3 | 0 | $3.28 |

Qualification runs and stopped attempts are not included; they are in the reports. The reviews by other models are not priced.

## 10. Conclusion

DDCE set out to build a robot system that extends itself. It ends with a smaller and firmer result: **before a robot acquires an ability, test whether it lacks one.** In our cases the cheaper explanations were often right, real gaps exist, and on the 13 adjudicated cases a current language model told them apart from a one-page description without being asked to diagnose. Whether a requested diagnosis helps in harder cases remains open.
