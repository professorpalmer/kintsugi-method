# Later work: a repair inside the weights (note of 2026-12-03)

This note is not part of report version 1.5. It gives the full text of one claim of the README: the results came
after the report, and a separate paper gives the data and the method. The rows of `EVIDENCE.md` do not hold these
numbers.

**The claim.** Later work has a weights edit that is a fix of the give-up habit at the return turn: fewer give-up
replies on a sealed block and on the file's own histories, no harm found at the turn where the tool is absent, and
none found with a simulated user.

**Terms.** At the return turn of BFCL miss_func, a tool that was withheld is back in the tool list; a give-up reply
still says that the tool is absent or that the task cannot be done. The edit is in a research file, not in a
release. Its unedited base file is the candidate map of Section 4.10 of the report, which misses the returned tool
more often than the shipped file [E7.1] and gives more give-up replies (231 against 57 on the sealed block below).

**Sealed block.** On a sealed block of 1,200 entries, each replayed on two recorded histories, the edit cuts the
give-up replies by about half against the base file (117 against 231 of 2,400 replies), and it also beats a placebo
edit of the same size in the same places (117 against 191).

**The file's own histories.** In a read of 600 new entries where each file makes its own history (a scripted
benchmark loop, not people), the counts are 22 against 75 for the base file and 22 against 60 for the placebo.

**Simulated user.** A read with a simulated user (tau3-bench telecom, 114 tasks, two seeds, a margin of 8 points,
one fit per file) found no harm in the tasks passed or in the hand-overs to a human agent. That benchmark has no
return turn, so it looks only for side effects, and a harm smaller than 8 points can pass.

Each of these reads was scored once, with its pass lines written before the read.

**Limits.** On the sealed replay the edited file does not reach the shipped file (117 against 57 give-up replies);
one model family; with the simulated user, one benchmark domain, no placebo arm, a test build and not a release
build, and a simulator, not a person.
