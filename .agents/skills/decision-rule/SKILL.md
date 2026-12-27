---
name: decision-rule
description: Use before asking the user to decide, choose between options, or confirm a default. Use it whenever you are about to write "Decision:", "Which do you prefer?", or "Should I...?". It limits user decisions to those only the user can make.
---

Each decision you hand to the user costs their attention. Ask only when the answer exists nowhere you can reach: it depends on the user's private preference, facts, or authority.

1. **Stop.** Do no more work on the task until the choice is settled.
2. **Resolve it yourself.** Check code, docs, memory, and past decisions. Weigh the options against the task's goal. Use the advisor if available. A sensible default counts as resolved: pick it, state it in one line, resume.
3. **Ask only if still unresolvable.** List the reasonable answers with the pros and cons that matter to the current scope.
4. **Reply with the decision only.** Name it once. Give no work update, repeat nothing, and omit decisions already made.

Success: the user sees no question, or one only they can answer.
