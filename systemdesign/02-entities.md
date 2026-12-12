# 02 · Entities

**Goal:** find the classes. Turn the requirements into a short list of things, each with one clear job.

---

## Technique: start from the nouns

Underline the nouns in your requirements and user journey. They are **candidates**, not classes yet.

> "A **driver** arrives with a **vehicle**, gets a **ticket** for a free **spot**, the **board** shows free spots, at **exit** they **pay** a **fee**."

## Technique: the own-data + own-behavior test

A noun becomes a class only if it has **both**:
- **its own data** (something to remember), and
- **its own behavior** (something it does or rules it enforces).

| Noun | Own data? | Own behavior? | Verdict |
|---|---|---|---|
| ParkingSpot | id, type, current vehicle | `canFit`, `assign`, `release` | **class** |
| Ticket | id, vehicle, spot, entry time | `hoursParked` | **class** |
| Fee | just a number | computed by someone else | **field / return value** |
| Driver | nothing the system tracks | nothing | **not a class** (out of scope) |

## Trick: hidden classes come from processes

Some classes aren't obvious nouns. They are the **record of a process** that spans time.

- Parking spans entry → exit, so something must remember it: **Ticket**.
- An ATM visit spans card-in → card-out: **Session**.
- A shop purchase: **Order**.

Ask: *"What has to be remembered between two steps of the journey?"* That thing is a class.

## Trick: one thing vs the collection

Name the single item and the container separately. They have different jobs.

| One thing | The collection | Why separate |
|---|---|---|
| ParkingSpot | ParkingLot | a spot knows *itself*; the lot finds a free spot among many |
| Book | Library | a book has a title; a library searches and lends |

Lot-wide data (free counts, "is full") belongs to the collection, never to one item.

## Trick: fields that aren't classes

Many nouns are just **attributes** of another class.

- *Entry time* → field of Ticket.
- *Vehicle type* → `enum class VehicleType { BIKE, CAR }`, not a class.
- *Rate* → a value inside a helper (`rateFor()`).

Rule of thumb: a plain value, or a fixed set of choices, is a field or an enum.

---

## Doubts & traps

- **Making a class for every noun.** Run the data + behavior test.
- **Missing the process class** (Ticket/Session/Order). Without it, nobody remembers what happened at entry.
- **Merging the item and the collection** (putting `freeSpots--` inside ParkingSpot).
- **Classes for hardware or people that are out of scope.** If requirements excluded it, leave it out.
- **Subtypes:** only split into subclasses (Bike, Car) if they differ in data or behavior, or the problem explicitly lists them.

---

## Interview approach (≈5 min)

1. List the nouns from your requirements.
2. Cross out the ones that fail the data + behavior test; mark the ones that become fields or enums.
3. Ask "what must be remembered between steps?" to find hidden process classes.
4. Split item vs collection.
5. Write each class with a **one-line responsibility**, e.g. *"ParkingSpot: one spot: size, free or taken, current vehicle."* These lines drive the class design later.
