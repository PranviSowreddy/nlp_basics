# 04 · Class Design (C++)

**Goal:** turn each entity's one-line responsibility into a real C++ class: fields, types, constructor, methods, access.

---

## Technique: the 6-step recipe

| Step | Ask | Output |
|---|---|---|
| 1 | What does this object need to **remember**? | fields (nouns from the responsibility) |
| 2 | What **type** is each field? | table below |
| 3 | What's needed to **create** it? | constructor + initializer list |
| 4 | What can others **ask** it to do? | methods (verbs + rules it owns) |
| 5 | How is each parameter passed? | `const T&` / `T&` / `T*` |
| 6 | Who may touch what? | fields `private`, called methods `public` |

### Step 2: field types

| What it is | Type |
|---|---|
| simple value | `int`, `double`, `string`, `bool` |
| fixed set of choices | `enum class SpotType { BIKE, CAR }` |
| object I **own** (composition) | plain member or `unique_ptr<T>` |
| object I just **know** (association) | `T*` (can be empty or change) |

### Step 3: constructor

Must-exist-at-birth values are passed in; everything else gets a default.
```cpp
ParkingSpot(int id, SpotType type) : id(id), type(type) {}   // initializer list
```

### Step 4: methods
- Questions that don't change state → `const` (`isFree() const`)
- Actions that change state → `assign(...)`, `release()`

### Step 5: parameters

| Situation | Use |
|---|---|
| must exist, only read | `const T&` |
| must exist, will modify **or store** | `T&` |
| might be missing | `T*` |

### Illustration

```cpp
class ParkingSpot {                 // "one spot: size, free or taken, current vehicle"
private:
    int id;
    SpotType type;
    Vehicle* current = nullptr;     // association; nullptr = free
public:
    ParkingSpot(int id, SpotType type) : id(id), type(type) {}
    bool isFree() const { return current == nullptr; }
    bool canFit(const Vehicle& v) const { return isFree() && v.getType() == type; }
    void assign(Vehicle& v) { current = &v; }
    void release() { current = nullptr; }
};
```

---

## Tricks

- **Single source of truth.** `current == nullptr` *is* "free". Don't add a separate `bool free` that can disagree.
- **The constructor does the recording.** A Ticket is recorded by creating it; no `recordVehicle()` needed.
  ```cpp
  Ticket(int id, Vehicle& v, ParkingSpot& s)
      : id(id), vehicle(&v), spot(&s), entryTime(time(nullptr)) {}
  ```
- **Methods use the object's own fields.** If a method takes a parameter the object already stores, drop it (`hoursParked()`, not `timetaken(Vehicle&)`).
- **Put a rule in one place.** `canFit` already checks `isFree()`, so callers need one check, not two.
- **Call methods on the object itself.** `spot->canFit(v)`, not `lot.getStatus(spot)`.
- **Return `nullptr` for "not found / full"** when the result is a pointer (`Ticket* park(...)`).
- **Order matters when deleting.** Read everything you need (fee) *before* destroying the object (`removeTicket(t.getId())` last).
- **Put values that change together in one helper** (`rateFor(type)`): change prices in one place. (In SOLID this becomes its own class.)

---

## References vs pointers

| | Reference `T&` | Pointer `T*` |
|---|---|---|
| Can be empty? | no, must refer to something | yes, `nullptr` |
| Can be re-pointed? | no | yes |
| Use for | parameters that must exist | optional or changing links, association fields |

## Smart pointers: who owns it? (hotel-key analogy)

| Type | Analogy | Meaning | Use for |
|---|---|---|---|
| `unique_ptr<T>` | only **one key** to the room | single owner; object deleted when owner dies; can be *moved*, not copied | composition (lot owns spots) |
| `shared_ptr<T>` | several guests **share** keys | reference-counted; deleted when the **last** key is returned | genuinely shared ownership (rare in LLD) |
| `weak_ptr<T>` | a **visitor pass**: lets you check the room, doesn't keep it booked | doesn't count as an owner; call `lock()` to get a `shared_ptr` (empty if gone) | observers, back-links, breaking cycles |
| `T*` (raw) | just knowing the room number | no ownership at all | association |

```cpp
vector<unique_ptr<ParkingSpot>> spots;           // lot owns spots
spots.push_back(make_unique<ParkingSpot>(1, SpotType::CAR));

weak_ptr<Room> pass = sharedRoom;
if (auto r = pass.lock()) { /* room still exists, use r */ }
```

**Cycle leak:** if A holds `shared_ptr<B>` and B holds `shared_ptr<A>`, the counts never hit zero → memory leak. Fix: make one side `weak_ptr` (usually the child → parent back-link).

---

## Doubts & traps

1. **Raw pointer for an owned part.** Owned → plain member or `unique_ptr`, not `T*`.
2. **Plain `T&` doesn't prevent modification.** Read-only → `const T&`.
3. **Non-const `T&` is right when you store the address.** `park(Vehicle& v)` because the spot keeps `&v`.
4. **Lot-wide data in one item** (`bikespots--` in ParkingSpot). It belongs to the collection.
5. **Passing what the object already stores** (`Ticket::timetaken(Vehicle&)`).
6. **Forgetting the failure path** (lot full → return `nullptr`).
7. **`shared_ptr` everywhere.** Default to `unique_ptr`; reach for `shared_ptr` only when ownership is truly shared.

---

## Interview approach (≈10–15 min)

1. Pick the 2–3 **core** classes first (the item, the process record, the collection). Don't write every class.
2. For each, say the responsibility line, then go through Steps 1–6 out loud.
3. Choose pointer types straight from your relationships table (composition → `unique_ptr`, association → `T*`, dependency → parameter only).
4. Write the main flow methods (e.g. `park`, `unpark`) including the error paths.
5. Mention what you'd extract later ("rate logic could become a FeeCalculator") to lead into SOLID.
