# 01 · Requirements

**Goal:** turn a one-line problem ("design a parking lot") into a short, concrete list you and the interviewer agree on *before* drawing any class.

---

## Technique: the 4 categories

Sort every requirement into one of these. If a category is empty, you haven't asked enough.

| Category | Question it answers | Parking Lot illustration |
|---|---|---|
| **Features** | What can users *do*? | park, unpark, show free spots at the entrance |
| **Rules** | What must *always be true*? | fee = hours × rate (bike ₹20, car ₹50), partial hour rounds up |
| **Errors** | What happens when a rule *breaks*? | lot full, lost ticket, same vehicle twice, payment fails |
| **Out of scope** | What are we *not* building? | CCTV, gate hardware, real payment gateway |

## Technique: walk the user journey

Don't brainstorm randomly. Follow one user from start to finish and ask "what happens here?" at each step.

```
arrive → find a spot → get a ticket → (time passes) → exit → pay → leave
```

Each step gives you a feature. Each "what if this fails?" gives you an error.

## Trick: rule vs error

> **A rule says what must be true. An error says what happens when it isn't.**

- Rule: "a vehicle only parks in a spot of its type."
- Error: "no spot of that type is free → tell the driver the lot is full."

Every rule should have at least one matching error.

## Trick: always pick an answer

When something is open ("is there a minimum charge?"), don't leave it as a question. **Propose an answer and move on**: "I'll assume a 1-hour minimum; easy to change later." Interviewers want to see decisions, not a list of unknowns.

## Trick: concrete, not vague

| Vague ❌ | Concrete ✅ |
|---|---|
| "supports vehicles" | "bikes and cars; each has its own spot size" |
| "charges a fee" | "₹20/hr bike, ₹50/hr car, partial hour rounds up" |
| "handles errors" | "lot full → reject at entry; lost ticket → flat penalty" |

Concrete requirements become fields, methods and `if` checks later. Vague ones become nothing.

---

## Doubts & traps

- **Diving into classes too early.** Requirements first. Classes drawn before requirements get redrawn.
- **Only listing features.** Rules and errors are where the interesting design lives (fee logic, the "full" check).
- **No out-of-scope list.** Without it, the interviewer may expect hardware, payments, etc. Saying "out of scope" out loud protects your time.
- **Leaving questions unanswered.** Always assume something and say it.

---

## Interview approach (≈5 min)

1. Restate the problem in one line.
2. Ask 3–5 clarifying questions (who uses it, which types, how is money handled, scale).
3. Walk the user journey out loud.
4. Write the list in the 4 categories on the board.
5. State your assumptions for anything unanswered.
6. Confirm: "Is this the scope you want me to design?" Then move to entities.
