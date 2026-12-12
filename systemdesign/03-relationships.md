# 03 · Relationships

**Goal:** for every pair of entities, decide how they are connected. This decides fields, pointers and ownership in class design.

Five relationships, from loosest to tightest:
**Dependency** (uses-a) → **Association** (knows-a) → **Aggregation** (has-a, shared) → **Composition** (has-a, owned). Plus **IS-A** (inheritance).

---

## The 4-question method

Ask these **in order** and stop at the first answer that decides it.

| # | Question | Answer → Result |
|---|---|---|
| Q1 | Is B a *kind of* A? | yes → **IS-A** |
| Q2 | Does A *store* B as a member? | no (only a parameter or local) → **Dependency** |
| Q3 | Is B a *part* of A? | no (just refers to it) → **Association** |
| Q4 | If A is destroyed, does B die too? | yes → **Composition** · no → **Aggregation** |

```
kind of? ── yes → IS-A
   │no
stored as member? ── no → Dependency
   │yes
B is a part of A? ── no → Association
   │yes
B dies with A? ── yes → Composition
               └─ no  → Aggregation
```

### Examples for each
- **IS-A:** Car is a kind of Vehicle. (Ticket is *not* a kind of Spot.)
- **Dependency:** `ExitGate::processExit(Ticket& t)` creates a Payment, uses it, returns. Nothing stored.
- **Association:** Ticket stores which spot it's for, but the spot isn't *part of* the ticket.
- **Composition:** Spots are built inside the lot. No lot, no spots.
- **Aggregation:** A CashDispenser is created outside and handed to the ATM. Unplug it, put it in another ATM.

---

## Code hints

| Code | Usually |
|---|---|
| `class Car : public Vehicle` | IS-A |
| B only as a function parameter / local | Dependency |
| `Spot* spot;` member, not owned | Association |
| pointer/reference passed in via constructor | Aggregation |
| object or `unique_ptr` created inside | Composition |

---

## Dependency vs Association (the most confused pair)

**Key question: does A remember B after the job is done?**

| | Dependency | Association |
|---|---|---|
| Meaning | "I use you, then forget you" | "I keep your contact" |
| Where B appears | only inside a method (param/local) | as a member variable |
| Analogy | using a taxi for one ride | saving your doctor's number |
| Example | `Printer::print(Document& d)` | `class Order { Customer* customer; }` |

```cpp
class Driver { void drive(Car& c); };   // drives any car handed over → Dependency
class Driver { Car* myCar; };           // remembers their own car    → Association
```

> Whether B *survives* never decides dependency vs association. Only "is it stored?" does.

> **Tip:** a class whose job is to *record* something (Ticket, Receipt, Order) almost always stores what it records → association.

---

## Practice: Round 1 (answers)

| # | Pair | Answer | Decided by |
|---|---|---|---|
| 1 | House → Room | Composition | Q4 (rooms die with the house) |
| 2 | Dog → Animal | IS-A | Q1 |
| 3 | Library → Book | Aggregation | Q4 (books can move to another library) |
| 4 | Student → Course (enrolls) | Association | Q3 (course isn't part of the student) |
| 5 | Chef `cook(Knife& k)` | Dependency | Q2 (only a parameter) |
| 6 | Car → Engine (built in, scrapped with it) | Composition | Q4 |
| 7 | Team → Player | Aggregation | Q4 (player can join another team) |
| 8 | Order → Customer (remembers who placed it) | Association | Q3 |
| 9 | Printer `print(Document& d)` | Dependency | Q2 |
| 10 | Body → Heart | Composition | Q4 |

## Practice: Round 2 (dependency vs association)

| # | Pair | Answer |
|---|---|---|
| 1 | Patient → Doctor (assigned family doctor) | Association |
| 2 | Customer uses a Pen to sign the bill | Dependency |
| 3 | Teacher → Student (class list) | Association |
| 4 | Calculator `add(int a, int b)` | Dependency |
| 5 | Person → Passport (holds it) | Association |
| 6 | Traveller books a Cab ride | Dependency |
| 7 | Employee → Manager (reports to) | Association |
| 8 | Cook uses a Recipe for one dish | Dependency |

---

## Illustration: a full set of answers (Parking Lot)

| Pair | Relationship |
|---|---|
| ParkingLot → ParkingSpot | Composition |
| Car/Bike → Vehicle | IS-A |
| Ticket → ParkingSpot, Ticket → Vehicle | Association |
| ParkingSpot → Vehicle | Association |
| ExitGate → Payment | Dependency |
| ParkingLot → DisplayBoard | Composition |

---

## Doubts & traps (mistakes made in practice)

1. **Calling everything aggregation/composition when it's just a link.** Run Q2 and Q3 *before* the death test (Q4).
2. **Ticket → Spot is not composition.** The spot outlives the ticket and isn't part of it → association.
3. **ExitGate → Payment is not aggregation.** Payment is created inside the method and thrown away → dependency.
4. **Ticket → Vehicle is not dependency.** A recording class stores what it records → association.
5. **"Only one" decides *how many*, not *who owns it*.** Multiplicity ≠ ownership.
6. **"Does B survive?" is not the dependency test.** A taxi survives your ride and it's still dependency. Only "is it stored?" matters for Q2.
7. **Aggregation vs composition doubt:** ask *who creates it*. Created inside A → composition. Created outside and handed in → aggregation.

---

## Interview approach (≈3–5 min)

1. Only check pairs that actually talk to each other; don't do every combination.
2. Run Q1 → Q4 **out loud** for each pair: "Ticket isn't a kind of Vehicle, it stores it, it isn't part of the ticket → association."
3. Write a small table (pair → relationship), or draw arrows if asked for UML.
4. When unsure between aggregation and composition, state the assumption: "I'll say the lot creates its spots, so composition."
5. Carry the table into class design: it tells you *member vs parameter* and *owner (`unique_ptr`) vs pointer (`T*`)*.
