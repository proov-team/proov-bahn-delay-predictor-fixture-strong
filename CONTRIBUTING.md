# Contributing to this project

This is a **team** ProoV Deep Project, up to 4 people. What the reviewer trusts at the end
is not just the model's recall number, it's whether the commit history actually shows 4
people building something together. Two habits keep this repo trustworthy.

## 1. Commit as yourself, incrementally

Every teammate configures git with their own real name and email so the history reflects who
did the work:

```bash
git config user.name  "Your Name"
git config user.email "you@example.com"
```

Then commit **as you go**, across the whole build: a spread of small, dated commits from
every member over the two weeks is a far more credible record of real teamwork than one
person dumping the whole repo in a single commit the night before the deadline. Each commit
should do one thing and say what it did (`fix cancellation leak in load_clean.py`, not
`stuff`). A single-author commit dump, or a repo where only one teammate's name appears in
the log, reads from the outside like the rest of the team didn't actually build anything,
and it will be graded that way.

This isn't bureaucracy. It's what lets your **Findings & Decisions brief** and your **commit
history** tell the same story. When the brief says "we rejected the agent's random split
because it peeked at the future," there should be a commit, from whoever caught it, where
that fix landed.

## 2. Every member writes their own contribution statement, and the team owns one mistake

At submit, **each teammate individually writes a contribution statement**: what they
personally built, in their own words. This is collected by the platform and shown alongside
your scorecard, so it should match what your commits actually say.

Your graded deliverable is **the repo *and* a short brief**
([`docs/FINDINGS_AND_DECISIONS.md`](docs/FINDINGS_AND_DECISIONS.md), exported to PDF at
submit). The brief is where the team takes ownership together. It must explain, in your own
words:

- **The threshold call you made**: where you set the model's alert threshold (warn early
  for higher recall, or only when confident for higher precision), **and what that choice
  costs the commuter** (more false alarms, or more missed real delays).
- **The metric you chose and why**: recall or precision on the "late" class, tied to what a
  worried commuter actually needs, never bare accuracy.
- **What your AI agent got wrong, and how you caught or overrode it.** This is the most
  important beat. Directing an agent is the skill; catching where it was confidently wrong,
  the leaky `clean()`, the random split, the accuracy over-claim, or something new you hit,
  is how you prove the team understood the problem, not just prompted it.
- **Honest limitations, with real numbers**: what the model can't do, what data it hasn't
  seen, and where the recall/precision numbers actually land.

A brief that describes work the repo doesn't contain, or a repo whose behaviour the brief
can't explain, is a strong negative signal: it looks like the artifact was generated rather
than genuinely built and understood by the team. Keep the two consistent, and make the
ownership beat specific to what your team actually did.
