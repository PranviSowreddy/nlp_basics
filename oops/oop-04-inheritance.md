# OOP Lesson 4 (C++): Inheritance

Code: `interview-prep/code/oop/l4/*.cpp` (g++ 13, `-std=c++17`; outputs below are real).

## 1. What inheritance is

**Inheritance** lets a new class (**derived / child / subclass**) reuse and extend an existing class (**base / parent / superclass**). It models an **"is-a"** relationship: a `Car` *is a* `Vehicle`, a `Dog` *is an* `Animal`.

Test before using it: can you say "every X is a Y" and have every Y operation make sense for X? If not, use composition ("has-a", Lesson 7): a `Car` *has an* `Engine`, it is not an engine.

Why use it: code reuse, a natural hierarchy, and (Lesson 5) treating different child types through one base-class pointer (polymorphism).

## 2. Syntax and what a child gets (`a_basic.cpp`)

```cpp
class Vehicle {
protected:
    string brand; int speed = 0;
public:
    Vehicle(string b) : brand(b) { cout << "Vehicle ctor\n"; }
    ~Vehicle() { cout << "Vehicle dtor\n"; }
    void accelerate(int by) { speed += by; }
    void show() const { cout << brand << " at " << speed << " km/h\n"; }
};
class Car : public Vehicle {
    int doors;
public:
    Car(string b, int d) : Vehicle(b), doors(d) { cout << "Car ctor\n"; }   // call base ctor in the init list
    ~Car() { cout << "Car dtor\n"; }
    void honk() const { cout << brand << " says beep\n"; }                  // child can use protected brand
};
Car c("Swift", 4);
c.accelerate(60);   // inherited
c.show();           // "Swift at 60 km/h"
```
Output: `Vehicle ctor`, `Car ctor`, ..., `Car dtor`, `Vehicle dtor`.

A `Car` object physically **contains a `Vehicle` sub-object** plus its own members (`sizeof(Manager)` 48 vs `sizeof(Employee)` 40 in `g_slicing.cpp`).

### What is inherited and what is not
| Inherited | Not inherited |
|---|---|
| public and protected data members and functions | constructors (unless `using Base::Base;`, C++11) |
| private members (present in the object, but not accessible by name) | destructor (each class has its own; base's is called automatically) |
| | copy/move assignment operators (the child's generated one calls the base's) |
| | friends (friendship is not inherited) |

### Calling the base constructor
The base part is built **before** the child's body runs, so you choose its constructor in the **initializer list**: `Car(...) : Vehicle(b), doors(d) {}`. If you don't, the base's **default** constructor is used; if the base has none (like `Vehicle`), it's a compile error.

## 3. Constructor and destructor order (`b_order.cpp`)

```
create:
  1. GrandParent ctor      ← most-base first
  2. Parent ctor
  3. Member ctor           ← then the child's own members (in declaration order)
  4. Child ctor body       ← body runs last
destroy:
  Child dtor               ← exact reverse
  Member dtor
  Parent dtor
  GrandParent dtor
```
Rule: **construction goes base → members → derived body; destruction is the exact reverse.** Why: the child's code may use base members, so the base must exist first and die last.

## 4. Access specifiers + inheritance modes (`c_access.cpp`)

The mode (`public` / `protected` / `private`) in `class D : MODE Base` caps how visible inherited members become in `D`:

| Base member → | `public` inheritance | `protected` inheritance | `private` inheritance |
|---|---|---|---|
| public | public | protected | private |
| protected | protected | protected | private |
| private | not accessible | not accessible | not accessible |

Rule of thumb: **the result is the more restrictive of the two**.

```cpp
class PubD  : public Base    {};   // a.pub OK from main
class ProtD : protected Base {};   // b.pub error: now protected
class PrivD : private Base   {};   // c.pub error: now private; grandchildren can't see pub either
Base* q = &c;                      // error: 'Base' is an inaccessible base of 'PrivD'
```
- **`public` inheritance = "is-a".** It's what you use 99% of the time; only it allows converting `Derived*` to `Base*` from outside.
- **`private` inheritance = "implemented in terms of"**: reuse code without exposing the base's interface. Usually composition is clearer.
- Defaults: `class D : Base` is **private** inheritance; `struct D : Base` is **public**. A classic bug is forgetting `public`.

## 5. Types of inheritance (`d_types.cpp`)

```
Single        Multilevel      Hierarchical         Multiple             Hybrid (diamond)
Animal        Animal            Animal          Camera   Phone             Device
  |             |              /      \             \     /               /      \
 Dog           Dog           Dog      Cat         SmartPhone         Scanner  Printer
                |                                                          \      /
              Puppy                                                         Copier
```
| Type | Meaning | Example |
|---|---|---|
| Single | one base, one child | `Dog : Animal` |
| Multilevel | a chain | `Puppy : Dog : Animal` (Puppy can `eat`, `bark`, `play`) |
| Hierarchical | many children of one base | `Dog`, `Cat : Animal` |
| Multiple | one child, several bases | `SmartPhone : Camera, Phone` (can `click` and `call`) |
| Hybrid | a combination, typically producing a diamond | `Copier : Scanner, Printer`, both `: Device` |

C++ supports **multiple inheritance**; Java and C# allow it only for interfaces (a common comparison question).

## 6. The diamond problem and virtual inheritance (`e_diamond.cpp`)

```cpp
struct Device  { int id = 0; };
struct Scanner : Device {};
struct Printer : Device {};
struct Copier  : Scanner, Printer {};
```
A `Copier` now contains **two** `Device` sub-objects (one via Scanner, one via Printer). Real output:
```
without virtual:
  Device ctor
  Device ctor                    ← built twice
  two copies: 5 7 sizeof=8
```
`b.id = 5;` → `error: request for member 'id' is ambiguous`. You'd have to write `b.Scanner::id` / `b.Printer::id`, and the two can disagree (5 vs 7): one copier with two IDs.

**Fix: virtual inheritance.** Both middle classes inherit `virtual`ly, so all paths share **one** `Device`:
```cpp
struct Scanner : virtual Device { Scanner() : Device(1) {} };
struct Printer : virtual Device { Printer() : Device(2) {} };
struct Copier  : Scanner, Printer { Copier() : Device(99) {} };
```
```
with virtual:
  Device ctor id=99              ← built once, by Copier
  one copy: 5 5 sizeof=24
```
Key facts:
- `virtual` goes on the **middle** classes (Scanner, Printer), not on Copier.
- The **most-derived class (Copier) constructs the virtual base directly**; Scanner's `Device(1)` and Printer's `Device(2)` are ignored. That's why `id=99`.
- Cost: hidden pointers to locate the shared base (size 8 → 24 here) and slightly slower access.
- Many style guides avoid multiple inheritance of classes with data; inheriting from several pure interfaces (Lesson 6) is fine.

## 7. Name hiding (`f_hiding.cpp`)

If a child declares a function with the **same name** as a base function, it **hides all base overloads of that name**, even with different parameters:
```cpp
class Printer {
public:
    void print(int x) const;
    void print(double x) const;
};
class ColorPrinter : public Printer {
public:
    void print(const char* s) const;   // hides BOTH Printer::print
};
ColorPrinter c;
c.print("hi");          // OK
c.print(5);             // error: invalid conversion from 'int' to 'const char*'
c.Printer::print(5);    // OK with explicit qualification
```
Fix: `using Printer::print;` inside the child brings the base overloads back. Output then: `FixedPrinter text hi`, `Printer int 5`, `Printer double 2.5`.

Hiding (different signature or non-virtual) is **not** overriding (same signature + `virtual`, Lesson 5).

Related C++11 tools:
- `using Base::Base;` inherits the base's constructors.
- `class Sealed final {};` forbids inheriting from it (`cannot derive from 'final' base`).

## 8. Upcasting, downcasting, object slicing (`g_slicing.cpp`)

```cpp
Manager m("Asha", 90000, 8);
Employee* p = &m;   // upcast: always allowed implicitly (a Manager is an Employee)
Employee& r = m;    // upcast via reference
Employee e = m;     // SLICING: copies only the Employee part; teamSize is cut off
byValue(m);         // passing by value slices too
Manager* back = static_cast<Manager*>(p);   // downcast: needs an explicit cast
```
Output: the first four calls print `Asha earns 90000` (Employee's `info`), only `back->info()` prints `Asha manages 8`.

- **Upcasting** (Derived → Base) is safe and implicit.
- **Downcasting** (Base → Derived) needs a cast. `static_cast` doesn't check; if `p` didn't really point to a Manager, it's undefined behaviour. `dynamic_cast` checks at run time but needs a virtual function (Lesson 5).
- **Object slicing:** assigning or passing a derived object **by value** into a base object copies only the base part. Avoid it by using pointers or references.
- Note that even `p->info()` called `Employee::info`: without `virtual`, the function is chosen from the **pointer type** at compile time. Lesson 5 fixes this with `virtual`.

## Likely interview questions (with answers)

1. **What is inheritance? What relationship?** Reusing/extending a base class; "is-a".
2. **Inheritance vs composition?** is-a vs has-a; prefer composition unless the is-a is real (Lesson 7).
3. **What is not inherited?** Constructors, destructor, assignment operators, friends.
4. **Are private members inherited?** Yes (present in the object), but not accessible in the child.
5. **Order of constructors/destructors?** Base → members → derived body; destruction in reverse.
6. **How do you call a specific base constructor?** In the derived initializer list: `Car(...) : Vehicle(b)`.
7. **public vs protected vs private inheritance?** Table in section 4; public = is-a, private = implemented-in-terms-of.
8. **Default inheritance mode?** private for `class`, public for `struct`.
9. **Types of inheritance?** Single, multilevel, hierarchical, multiple, hybrid.
10. **What is the diamond problem? How is it solved?** Two copies of a common base and ambiguous access; solved with `virtual` inheritance on the middle classes.
11. **Who constructs a virtual base?** The most-derived class.
12. **Does Java support multiple inheritance?** Not of classes; only of interfaces. C++ does.
13. **What is name hiding? How do you fix it?** A child function with the same name hides all base overloads; `using Base::f;`.
14. **What is object slicing?** Copying a derived object into a base object by value loses the derived part; use pointers/references.
15. **Upcasting vs downcasting?** Derived→Base is implicit and safe; Base→Derived needs `static_cast` (unchecked) or `dynamic_cast` (checked).
16. **How do you stop a class from being inherited?** Mark it `final`.

## Practice (try before Lesson 5)

Build `Person → Employee → Manager` (multilevel) and `Person → Student` (hierarchical), each with a constructor that prints and passes arguments to its base. Add a `TeachingAssistant : Student, Employee` and observe the diamond on `Person`; fix it with virtual inheritance and check which constructor builds `Person`. Finally, pass a `Manager` by value to a function taking `Employee` and see the slicing.
