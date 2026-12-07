# OOP Lesson 3 (C++): Encapsulation, Getters/Setters, `const`, `friend`

Code: `interview-prep/code/oop/l3/*.cpp` (g++ 13, `-std=c++17`; outputs below are real).

## 1. What encapsulation really means

**Encapsulation = bundling data with the functions that operate on it, and restricting direct access to the data.** Two parts:
1. **Bundling:** data + methods live in one class.
2. **Data hiding:** data is `private`; the outside world goes through a small `public` interface.

The goal is to protect an **invariant**: a rule that must always be true for the object to make sense (e.g. "balance ≥ 0", "temperature ≥ −273.15 °C", "a date's month is 1 to 12"). If the data is public, any line of code anywhere can break the rule.

```cpp
struct RawAccount { double balance; };
RawAccount r{100};
r.balance = -5000;          // nothing stops this → prints "raw: -5000"
```

**Data hiding vs encapsulation** (often asked): data hiding is one part of encapsulation (making members private). Encapsulation is the bigger idea of bundling data with behaviour behind an interface.

### Benefits (say these in interviews)
- **Validation / invariants:** bad values are rejected at one place.
- **Flexibility:** you can change the internal representation (store cents instead of rupees, cache a value, add logging) without changing any code that uses the class.
- **Easier debugging:** only the class's own functions can change its state, so a bad value has a small set of suspects.
- **Read-only or write-only access:** provide a getter but no setter, or vice versa.

---

## 2. Getters and setters (`a_getset.cpp`)

```cpp
class Account {
    string owner;
    double balance = 0;
public:
    Account(string o, double initial) : owner(o) {
        if (initial < 0) throw invalid_argument("negative opening balance");
        balance = initial;
    }
    double getBalance() const { return balance; }         // getter: read-only
    const string& getOwner() const { return owner; }      // const ref: no copy, caller can't edit
    void deposit(double amt) {
        if (amt <= 0) throw invalid_argument("deposit must be positive");
        balance += amt;
    }
    bool withdraw(double amt) {
        if (amt <= 0 || amt > balance) return false;
        balance -= amt; return true;
    }
    // deliberately NO setBalance()
};
```
Output: `withdraw(1000)` → `0` (refused), balance `150`; `deposit(-10)` → `error: deposit must be positive`.

```cpp
class Temperature {
    double celsius;
public:
    void setCelsius(double c) {
        if (c < -273.15) throw out_of_range("below absolute zero");
        celsius = c;
    }
    double getFahrenheit() const { return celsius * 9 / 5 + 32; }   // computed on demand
};
```
Output: `25 °C → 77`; `setCelsius(-300)` → `error: below absolute zero`.

Design points:
- **Validate in constructors too**, otherwise an object can be born invalid.
- **Don't write a getter + setter for every field by reflex.** `getX()/setX()` with no checks is public data with extra typing. Expose **behaviour** (`deposit`, `withdraw`) instead of raw state (`setBalance`). This is the "Tell, don't ask" principle.
- **Return large members by `const&`** (`const string& getOwner() const`) to avoid a copy while preventing modification. Never return a non-const reference or pointer to private data; that hands out the keys and breaks encapsulation.
- `getFahrenheit()` shows a "getter" for a value that is not stored. Callers can't tell, which is the point of hiding the representation.

---

## 3. `const` in depth (`b_const.cpp`)

### const member functions
`size_t count() const` promises not to modify the object. Technically, inside it `this` is `const Library*`, so writing to any member is a compile error.

Rules:
- A **const object** (or const reference / pointer to one) can call **only const member functions**.
```cpp
void printAll(const Library& lib) {
    lib.count();     // OK, const
    lib.add("x");    // error: passing 'const Library' as 'this' argument discards qualifiers
}
```
That is the real g++ message; learn to recognise it.
- **Mark every function that doesn't change state as `const`.** Otherwise your class can't be used through `const&`, which is how objects are normally passed.

### Passing objects as `const T&`
`void printAll(const Library& lib)`: no copy (fast), and the function can't modify the caller's object (safe). Default for passing any non-trivial object you only read.

### const overloading
You can have two versions of a function that differ only in `const`; the compiler picks by the object's constness:
```cpp
string& at(size_t i)             { return books[i]; }   // for non-const objects: allows edits
const string& at(size_t i) const { return books[i]; }   // for const objects: read-only
```
Output: `lib.at(0) = "Mahabharata"` prints `(non-const at)`; inside `printAll` it prints `(const at)`. `std::vector::operator[]` works exactly this way.

### `mutable`
A `mutable` member can be changed even inside a const function. Use it only for things that don't affect the object's logical value: caches, lookup counters, a mutex.
```cpp
mutable int lookups = 0;
size_t count() const { lookups++; return books.size(); }   // allowed
```
Output: `lookups=3` (1 call per loop check in `printAll`).

### `const` with pointers (classic trick question)
Read right to left:
| Declaration | Can change the pointer? | Can change the value? |
|---|---|---|
| `const int* p` (= `int const* p`) | yes | **no** ("pointer to const int") |
| `int* const p` | **no** | yes ("const pointer to int") |
| `const int* const p` | no | no |

```cpp
const int* p1 = &x;  p1 = &y;   // OK      (*p1 = 5 would be an error)
int* const p2 = &x;  *p2 = 5;   // OK      (p2 = &y would be an error)
```

---

## 4. `friend` (`c_friend.cpp`)

A class can grant a specific **non-member function** or **another class** access to its private members.

### Friend function
```cpp
class Point {
    int x, y;
public:
    Point(int x, int y) : x(x), y(y) {}
    friend ostream& operator<<(ostream& os, const Point& p);
};
ostream& operator<<(ostream& os, const Point& p) {     // not a member, no Point::
    return os << "(" << p.x << ", " << p.y << ")";     // may read private x, y
}
cout << a;   // (1, 2)
```
**Why must `operator<<` be a friend, not a member?** A member operator's left operand is always the object itself (`a << cout`). For `cout << a`, the left operand is `ostream`, a class you can't edit, so it must be a free function; and to read private data, a friend.

### Friend class
```cpp
class Engine { int rpm = 0; friend class Mechanic; };
class Mechanic { public: void tune(Engine& e) { e.rpm = 3000; } };   // "tuned to 3000"
```
Every member function of `Mechanic` can access `Engine`'s private members.

### Properties of friendship (interview favourites)
- **Granted, not taken:** only the class itself can declare a friend.
- **Not mutual:** `Mechanic` is Engine's friend; Engine gets no access to Mechanic's privates.
- **Not inherited:** a class derived from `Mechanic` is not Engine's friend.
- **Not transitive:** a friend of my friend is not my friend.
- A friend function is **not a member**: no `this`, not called with `obj.`, and access specifiers don't affect where you place the declaration.

### Does `friend` break encapsulation?
Somewhat, which is why to use it sparingly. Accepted uses: operator overloads that need the other operand on the left (`<<`, `>>`, symmetric `+`), and tightly coupled pairs (a container and its iterator, a class and its unit tests). If many unrelated things need to be friends, the design is wrong.

---

## 5. Encapsulation in the four pillars

| Pillar | Lesson |
|---|---|
| Encapsulation | this lesson |
| Inheritance | Lesson 4 (note: `protected` deliberately weakens encapsulation for children) |
| Polymorphism | Lesson 5 |
| Abstraction | Lesson 6 |

---

## Likely interview questions (with answers)

1. **What is encapsulation?** Bundling data with its methods and restricting direct access, so the object protects its own invariants.
2. **Encapsulation vs data hiding?** Data hiding (private members) is part of encapsulation; encapsulation also includes bundling behaviour with data.
3. **Encapsulation vs abstraction?** Encapsulation hides the data/implementation (how it's protected); abstraction hides complexity and shows only essential behaviour (what it does).
4. **Why use getters/setters instead of public variables?** Validation, read-only access, freedom to change the representation, a single place to debug or log.
5. **Are getters/setters always good?** No; trivial ones for every field add little. Prefer behaviour-based methods.
6. **What is a const member function?** It can't modify members (`this` is a pointer to const); it's the only kind callable on const objects.
7. **What does `mutable` do?** Lets a member change inside const functions; for caches and counters.
8. **Can you overload on `const`?** Yes, `T& at()` and `const T& at() const`; the object's constness selects one.
9. **`const int*` vs `int* const`?** Pointer to const value vs const pointer.
10. **What is a friend function? Is it a member?** A non-member granted access to private members; not a member, no `this`.
11. **Is friendship inherited, mutual, transitive?** None of the three.
12. **Why is `operator<<` usually a friend?** Left operand is `ostream`, so it can't be a member of your class; it needs private access.
13. **Does `friend` violate encapsulation?** Partly; acceptable for operators and tightly coupled classes, used sparingly.
14. **Why return `const string&` from a getter?** Avoids copying and prevents modification of the internal member.

## Practice (try before Lesson 4)

Write a `Date` class (day, month, year) that can never hold an invalid date: validate in the constructor and in `setDate` (handle month lengths and leap years), give `const` getters, a `nextDay()` function, and a friend `operator<<` printing `DD/MM/YYYY`. Then try calling `nextDay()` through a `const Date&` and read the compiler error.
