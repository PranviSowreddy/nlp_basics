# OOP Lesson 1 (C++): Classes, Objects, Access Specifiers, Constructors, Destructors (detailed)

OOP track in C++ with everyday examples (own numbering):
1. Classes and objects, access specifiers, `this`, constructor/destructor basics, `static` members ← this lesson
2. Constructors in depth: copy, move; shallow vs deep copy; rule of 3/5; RAII
3. Encapsulation: getters/setters, `const` member functions, `friend`
4. Inheritance: access modes; single, multilevel, multiple, hierarchical, hybrid; diamond problem and `virtual` inheritance
5. Polymorphism: compile time (overloading, templates) vs run time (`virtual`, vtable, `override`, virtual destructor)
6. Abstraction: pure virtual functions, abstract classes, interfaces
7. Composition vs inheritance, and SOLID
8. Design patterns: Singleton, Factory, Strategy, Observer
9. OOP design rounds: parking lot, library system, LRU cache

All code below was compiled with g++ 13 (`-std=c++17`) and the outputs shown are real.
Files: `interview-prep/code/oop/l1_bank_account.cpp` (overview) and `interview-prep/code/oop/l1_detail/*.cpp` (one file per topic).

---

## 1. Why OOP at all?

Procedural code keeps data (variables) and functions separate: any function can change any data. As a program grows, nobody knows who changed `balance` and why. OOP groups data with the only functions allowed to change it, so:
- bugs are local (only `BankAccount`'s functions can break a balance),
- code models the real world (an `Account`, a `Car`, a `Student`),
- you can reuse (inheritance, composition) and extend (polymorphism) without editing working code.

### The four pillars

| Pillar | Meaning | Everyday example | C++ tool |
|---|---|---|---|
| **Encapsulation** | Bundle data + functions; hide the data | Balance is private; change it only via `deposit`/`withdraw` | `class`, `private`, getters/setters |
| **Abstraction** | Expose *what*, hide *how* | Brake pedal hides hydraulics; `sort()` hides the algorithm | public interface, abstract classes |
| **Inheritance** | Reuse and extend an existing class ("is-a") | `Car` is a `Vehicle` | `class Car : public Vehicle` |
| **Polymorphism** | One interface, many forms | `shape->area()` differs for circle vs rectangle | overloading, `virtual` functions |

**Encapsulation vs abstraction** (very common question): encapsulation is the *mechanism* (hide data behind private + functions); abstraction is the *design idea* (show only what the user needs). Encapsulation is how you achieve abstraction at the class level.

---

## 2. Class vs object

- **Class**: a user-defined type, a blueprint. Declaring it allocates no memory for data.
- **Object**: an instance of the class. Each object has its own copy of the non-static data members, but all objects share one copy of each member function's code.

```cpp
class Car { string colour; int speed; public: void drive(); };   // blueprint
Car mine;     // object 1
Car yours;    // object 2 (separate colour/speed, same drive() code)
```

Analogy: the class is the architect's plan of a flat; objects are the actual flats built from it. Same layout, different furniture.

Ways to create objects:
```cpp
Car a;                 // default constructor, stack
Car b("Honda", 180);   // parameterized, stack
Car c{};               // brace init, default constructor
Car* d = new Car();    // heap, returns a pointer
Car e();               // TRAP: declares a FUNCTION named e returning Car ("most vexing parse"), not an object
```

---

## 3. Access specifiers in detail (`l1_detail/a_access.cpp`)

```cpp
class Vehicle {
public:    int wheels = 4;          // anyone
protected: int engineCC = 1200;     // Vehicle + derived classes
private:   int chassisNo = 98765;   // Vehicle only
public:
    void show() { cout << wheels << " " << engineCC << " " << chassisNo; }  // all OK inside
};
class Car : public Vehicle {
public:
    void info() {
        cout << wheels << engineCC;  // OK: public and protected are visible in a child
        // cout << chassisNo;        // ERROR: private stays private, even to children
    }
};
int main() {
    Car c;
    c.wheels;      // OK
    // c.engineCC; // ERROR: protected is not visible from outside
}
```

| | Inside the class | Derived class | Outside (e.g. `main`) |
|---|---|---|---|
| `public` | ✓ | ✓ | ✓ |
| `protected` | ✓ | ✓ | ✗ |
| `private` | ✓ | ✗ | ✗ |

Points to remember:
- Access is checked **at compile time** and applies **per class, not per object**: a `BankAccount` member function can read another `BankAccount` object's private `balance` (this is how copy constructors work).
- A derived class **does inherit** private members (they are inside the object, `sizeof` includes them); it just cannot name them directly.
- `friend` functions/classes can access private members (Lesson 3).
- **Why make data private?** You can validate (reject a negative deposit), change the internal representation later without breaking users, and keep the object always valid (an *invariant*, like "balance ≥ 0").

### `class` vs `struct`

The only difference: default access. `class` → private members and private inheritance by default; `struct` → public. Both can have constructors, functions, inheritance, virtual functions. Convention: `struct` for plain data bundles (`struct Point { int x, y; };`), `class` when there are rules to protect.

---

## 4. Member functions: inside vs outside the class (`h_inout.cpp`)

```cpp
class Rectangle {
    double w, h;
public:
    Rectangle(double w, double h) : w(w), h(h) {}
    double area() const { return w * h; }   // defined inside: implicitly inline
    double perimeter() const;               // only declared here
    void scale(double k);
};
double Rectangle::perimeter() const { return 2 * (w + h); }   // :: = "perimeter that belongs to Rectangle"
void Rectangle::scale(double k) { w *= k; h *= k; }
```
- `::` is the **scope resolution operator**. Without `Rectangle::`, `perimeter` would be a free function with no access to `w`, `h`.
- Functions defined inside the class body are implicitly `inline` (a hint; it mainly lets the definition sit in a header without linker errors).
- Real projects: class declaration in `Rectangle.h`, definitions in `Rectangle.cpp`.
- **`const` member function** (`area() const`): promises not to modify the object. A `const Rectangle` object can only call `const` functions, so `fixed.area()` works but `fixed.scale(2)` is a compile error. Mark every function that doesn't modify state as `const`.

Output: `12 14`, then `48` after scaling by 2.

---

## 5. Constructors in detail (`b_ctor.cpp`)

A constructor is a special member function that **initialises** a new object.
Rules: same name as the class; **no return type** (not even `void`); called automatically; can be overloaded; usually public (a private constructor is used for Singleton, Lesson 8); **cannot be virtual**.

```cpp
class Car {
    string brand; int speed; const int maxSpeed;
public:
    Car() : brand("Unknown"), speed(0), maxSpeed(120) {}           // default constructor
    Car(string b, int m) : brand(b), speed(0), maxSpeed(m) {}      // parameterized
    Car(string b) : Car(b, 150) {}                                 // delegating (C++11)
};
Car c1;                 // "default ctor"
Car c2("Honda", 180);   // "param ctor Honda"
Car c3("Tata");         // "param ctor Tata" then "delegating ctor"
```

### Types (Lesson 1 level; Lesson 2 covers copy/move)
| Type | Signature | When it runs |
|---|---|---|
| Default | `Car()` (or all params defaulted, `Car(int s = 0)`) | `Car c;` |
| Parameterized | `Car(string, int)` | `Car c("Honda", 180);` |
| Delegating | `Car(string b) : Car(b, 150)` | reuses another constructor |
| Copy | `Car(const Car&)` | `Car d = c;` (Lesson 2) |
| Move | `Car(Car&&)` | from temporaries (Lesson 2) |

### The "free" default constructor
- If you write **no** constructor, the compiler generates a default one (it default-initialises members, so `int`s are **garbage** unless you gave them a default like `int speed = 0;`).
- As soon as you write **any** constructor, the free one disappears: with only `Bike(int cc)`, `Bike k;` fails to compile. Bring it back with `Bike() = default;`.

### Member initializer list vs assignment in the body
```cpp
Car(string b) : brand(b) {}      // initialises brand directly (one step)
Car(string b) { brand = b; }     // default-constructs brand, THEN assigns (two steps)
```
The initializer list is **required** for: `const` members (`maxSpeed`), reference members, members with no default constructor, and base-class constructors. It is also faster for class-type members.

### Initialisation-order trap
Members are initialised in the order they are **declared in the class**, not the order you write them in the list:
```cpp
struct Order { int b; int a; Order(int x) : a(x), b(a + 1) {} };
Order o(5);   // a=5 b=1  → b was computed from a BEFORE a was set (garbage)
```
`-Wall` warns: `'Order::a' will be initialized after [-Wreorder]`. Always keep the list in declaration order.

---

## 6. Destructors in detail (`c_dtor.cpp`)

Rules: `~ClassName()`; no parameters; no return type; **exactly one per class** (cannot be overloaded); called automatically; **can and often should be virtual** (Lesson 5). Job: release resources the object owns (memory, files, sockets, locks).

```cpp
Tracker global("global");
void f() { Tracker t("in f()"); }
int main() {
    Tracker a("a"); Tracker b("b");
    { Tracker inner("inner"); }
    f();
    Tracker* h = new Tracker("heap"); delete h;
    Tracker* leak = new Tracker("leaked");     // never deleted
}
```
Real output:
```
  create global          ← globals are built before main
main starts
  create a
  create b
  create inner
  end of inner block
  destroy inner          ← end of its { } block
  create in f()
  leaving f
  destroy in f()         ← when f returns
  create heap
  destroy heap           ← exactly at delete
  create leaked          ← no "destroy leaked" ever: memory leak
main ends
  destroy b              ← reverse order of creation
  destroy a
  destroy global         ← after main
```

When a destructor runs:
| Object kind | Destroyed when |
|---|---|
| Local (stack) | Its enclosing `}` is reached (also when an exception unwinds the stack) |
| Heap (`new`) | You call `delete` (never, if you forget → leak) |
| Global / `static` | After `main` returns |
| Member of another object | After the owner's destructor body runs |

Why reverse order? Later objects may depend on earlier ones (b may use a), so the dependents are torn down first.

---

## 7. The `this` pointer in detail (`d_this.cpp`)

Every non-static member function secretly receives a pointer to the object it was called on. `c.add(5)` is roughly compiled as `Counter::add(&c, 5)`, and inside, that pointer is `this`.

```cpp
class Counter {
    int count;
public:
    Counter(int count) { this->count = count; }        // 1. parameter hides member: this-> picks the member
    Counter& add(int x) { count += x; return *this; }  // 2. return the object itself → chaining
    bool isSame(const Counter* other) const { return this == other; }  // 3. compare identity
};
Counter c(10);
c.add(5).add(3).add(2);    // count = 20
c.isSame(&c);              // 1
```
Facts:
- Type of `this` in a non-const function of `Counter`: `Counter* const` (you can't reassign `this`). In a `const` function: `const Counter* const`, which is *why* const functions can't modify members.
- `*this` is the object itself; returning `Counter&` (a reference) avoids copying and makes chaining work. Returning `Counter` by value would chain on copies.
- **Static functions have no `this`**, so they cannot touch non-static members.
- `delete this;` is legal but dangerous; mention only if asked.

---

## 8. `static` members in detail (`e_static.cpp`)

```cpp
class Employee {
    string name; int id;
    static int nextId;                          // declared in class
public:
    inline static string company = "Acme";      // C++17: declare + define inside
    Employee(string n) : name(n), id(nextId++) {}
    static int peekNextId() { return nextId; }  // no this
};
int Employee::nextId = 101;                     // definition: exactly once, in one .cpp
```
Output: `101 Ravi @ Acme`, `102 Sita @ Acme`, `103 Arjun @ Acme`; after `Employee::company = "Globex";` Ravi shows `@ Globex`; `peekNextId()` → `104`.

- **Static data member:** one copy per class, shared by all objects, exists even with zero objects. Lives in static storage, not inside each object (so it doesn't add to `sizeof`). Uses: counters, ID generators, shared config.
- Why define it outside? The class body is only a declaration; storage must be created exactly once somewhere. C++17 `inline static` lets you do it in the class.
- **Static member function:** called as `Employee::peekNextId()` without an object; no `this`; can only use static members. Uses: factory functions, utilities, Singleton's `getInstance()`.
- Don't confuse with a `static` local variable inside a function (keeps its value between calls) or a `static` global (visible only in that file).

---

## 9. Stack vs heap objects in detail (`g_heap.cpp`)

```cpp
Book s("Stack Book");                    // automatic lifetime
Book* raw = new Book("Raw Heap Book");   // manual lifetime
raw->read(); (*raw).read();              // -> is shorthand for (*p).
delete raw; raw = nullptr;               // free it, and don't leave a dangling pointer
Book* arr = new Book[2]{Book("A"), Book("B")};
delete[] arr;                            // arrays MUST use delete[]  (destroys B then A)
{ auto smart = make_unique<Book>("Smart Book"); smart->read(); }   // freed at } automatically
```

| | Stack | Heap |
|---|---|---|
| Create | `Book b(...)` | `new Book(...)` |
| Free | Automatic at `}` | `delete` / `delete[]` |
| Speed | Very fast | Slower (allocator) |
| Size | Small (MBs) | Large |
| Use when | Default choice | Size unknown at compile time, object must outlive the function, polymorphism through base pointers |

Heap bugs to name in interviews:
- **Memory leak:** `new` without `delete`.
- **Dangling pointer:** using a pointer after `delete` (set it to `nullptr`).
- **Double delete:** crash / undefined behaviour.
- **`new[]` with `delete`** (instead of `delete[]`): undefined behaviour.
Modern answer: avoid raw `new`/`delete`; use `std::unique_ptr` (single owner) or `std::shared_ptr` (shared ownership). That's RAII: the smart pointer's destructor does the `delete`. Lesson 2 covers it properly.

---

## 10. Size of an object in detail (`f_size.cpp`)

```cpp
class Empty {};                              // sizeof = 1
class A { char c; int i; char d; };          // sizeof = 12
class B { int i; char c; char d; };          // sizeof = 8
class C { int i; static int s; void f(){} }; // sizeof = 4
class V { int i; virtual void f(){} };       // sizeof = 16 (on 64-bit)
```
- **Only non-static data members count** (C is just its `int`). Functions live once in the code segment; statics live in static storage.
- **Empty class = 1 byte** so that two distinct objects (`e1`, `e2`) have distinct addresses.
- **Padding:** an `int` must start at an address that is a multiple of 4. In A: `c`(1) + 3 padding + `i`(4) + `d`(1) + 3 padding = 12. Reordering (B) packs the two chars together: 4 + 1 + 1 + 2 padding = 8. Tip: declare members from largest to smallest.
- **Virtual functions add a hidden vptr** (8 bytes on 64-bit), plus alignment: 8 + 4 + 4 padding = 16 (Lesson 5).

---

## Likely interview questions (with answers)

1. **Four pillars of OOP?** Encapsulation, abstraction, inheritance, polymorphism, each with one example (section 1).
2. **Encapsulation vs abstraction?** Encapsulation hides data behind an interface (mechanism); abstraction exposes only essential behaviour (design).
3. **Class vs object?** Blueprint vs instance; class takes no memory for data, each object does.
4. **`class` vs `struct`?** Default access (private vs public), including default inheritance mode.
5. **`private` vs `protected`?** Protected is also visible in derived classes.
6. **Are private members inherited?** Yes, they're in the derived object, but not accessible by name.
7. **Can a constructor be private? virtual? return a value?** Private yes (Singleton); virtual no; no return type.
8. **What if you don't write a constructor?** Compiler generates a default one; writing any constructor removes it (`= default` brings it back).
9. **Why use an initializer list?** Required for `const`, references, base classes, members without default constructors; avoids default-construct-then-assign.
10. **In what order are members initialised?** Declaration order, not initializer-list order.
11. **Can a destructor be overloaded? virtual?** No; yes, and must be virtual in a polymorphic base.
12. **Order of destruction?** Reverse of construction.
13. **What is `this`? Type?** Pointer to the current object; `X* const`, or `const X* const` in const functions; not in static functions.
14. **Static data member: where stored, why defined outside?** Static storage, one per class; class body only declares it.
15. **Can a static function access non-static members?** No, it has no `this`.
16. **`sizeof` empty class?** 1. **With a virtual function?** Adds a vptr.
17. **`delete` vs `delete[]`?** `delete[]` for arrays from `new[]`, calls every element's destructor.
18. **What does `Car c();` do?** Declares a function, not an object.

## Practice (try before Lesson 2)

Write a `Student` class with private `name`, `roll`, `marks[3]`; a constructor using an initializer list; a `const` function `average()`; a static counter of students created; and a destructor that prints a message. Create two students on the stack, one on the heap (delete it in the middle of `main`), and one inside an inner `{ }` block. Predict the order of every constructor and destructor message before running it.
