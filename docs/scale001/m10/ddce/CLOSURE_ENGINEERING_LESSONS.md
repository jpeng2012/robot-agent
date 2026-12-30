# Engineering lessons for the final DDCE closure report

Input for the closure report. The completion plan is unchanged by this file.

## 1. A launch check must be tested in the state in which it will run (recorded 2026-12-24, on the user's word)

**The defect:** the preflight ran a test that could pass only while no authorization (GO) existed. A launch always has one, so the launch could never begin. Every test run before it was made without a GO and passed.

**It came back:**

| When | What | Found | Cost |
|---|---|---|---|
| ATT2-P2 attempt 4 (`6d9b88f`) | a pinned test asserted that the real freeze and GO were absent | before the launch | a corrected freeze list |
| ATT4-P2B before its freeze (D1, `085245a`) | related: two new tests were skipped, and the preflight accepts no skip | by Neon, before the freeze | one correction round |
| ATT4-P2B attempt 2, launch 1 (`9541a8d`) | a pinned test asserted that no GO exists | by the launch itself | one freeze, one unused GO, one more decision by the user |

No GPU time was lost and no result was affected: the preflight failed closed each time.

**Why it came back:** the first correction repaired one test. It did not become a rule, and neither the implementer's nor the reviewers' checklist asked for a full test run with a GO in place.

**Rules that follow:**

1. A test never reads the real GO, freeze or output folder. It makes its own.
2. A test about authorization runs in both states, without and with a valid GO.
3. Before a freeze is proposed, the preflight's own test function runs in full in a scratch copy with a valid GO and an output folder in place.
4. A reviewer's brief names the state of the GO in which the tests were run.

**In place now:** `tests/test_m10_att4_p2b_r2.py`, `test_attempt_1_is_untouched_and_the_layer_leaves_nothing_behind`, in both states, part of every preflight of this bench.

## 2. Check for room before paying for a comparison (recorded 2026-12-24)

**What happened:** in ATT4-P3 the simplest arm made no mistake, so no other arm could be better. A reviewer reading its pages had decided all 13 judged cases correctly beforehand, and the protocol said that this could happen. The run cost $3.28 and answered less than it could have.

**It had been noted before:** the [portfolio review](PORTFOLIO_REVIEW.md) §1 asks to check before a session that the panel leaves headroom.

**Rules that follow:**
1. Before a comparison is frozen, run the simplest arm alone on a few cases outside the panel that are meant to be equally hard. If it makes no mistake, the panel cannot show a gain.
2. If that is not possible, state beforehand which result would mean "no room", as P3's protocol did. It kept a ceiling from being read as evidence against diagnosis.
