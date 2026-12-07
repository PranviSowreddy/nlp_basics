# OOP Lesson 5 (C++): Polymorphism, Virtual Functions, the vtable

Code: `interview-prep/code/oop/l5/*.cpp` (g++ 13, `-std=c++17`; outputs below are real).

## 1. What polymorphism is

**Polymorphism = "many forms": one interface, different behaviour depending on the type.** The same call `shape->area()` computes a circle's area for a Circle and a rectangle's for a Rect.

| | Compile-time (static) | Run-time (dynamic) |
|---|---|---|
| Decided | by the compiler | while the program runs |
| Mechanisms | function overloading, operator overloading, templates | virtual functions + base pointers/references |
| Binding | early / static binding | late / dynamic binding |
| Cost | none | one indirect call through the vtable |
| Flexibility | types fixed at compile time | new derived types work with old code |

---

## 2. Compile-time: function overloading (`a_overload.cpp`)

Same name, **different parameter list** (number, types, or order) in the same scope.
```cpp
int    add(int a, int b);                 // add(2, 3)        → "int,int -> 5"
double add(double a, double b);           // add(2.5, 3.5)    → "double,double -> 6"
int    add(int a, int b, int c);          // add(1, 2, 3)     → "3 ints -> 6"
string add(const string&, const string&); // → "string -> foobar"
```
Rules:
- **Return type alone cannot distinguish overloads**: `double add(int, int)` next to `int add(int, int)` is an error. (The call `add(2,3)` gives the compiler no way to choose by return type.)
- **Ambiguity is an error**: `add(2, 3.5)` → `error: call of overloaded 'add(int, double)' is ambiguous` (both overloads need one conversion).
- Resolution order: exact match → promotion (`char`→`int`, `float`→`double`) → standard conversion (`int`→`double`) → user-defined conversion.
- `const` on a member function and `T&` vs `const T&` parameters **do** count (Lesson 3's `at()` overloads).
- **Default arguments** are an alternative: `void greet(string name, string msg = "Hello")` → `Hello, Ravi`, `Namaste, Sita`. Defaults must be the trailing parameters.

### Templates (generic polymorphism)
```cpp
template <typename T>
T maxOf(T a, T b) { return a > b ? a : b; }
maxOf(3, 7);                     // 7       (compiler generates maxOf<int>)
maxOf(2.5, 1.5);                 // 2.5     (maxOf<double>)
maxOf<string>("apple", "banana");// banana
```
One definition, the compiler stamps out a version per type. Also compile-time polymorphism.

---

## 3. Compile-time: operator overloading (`b_operator.cpp`)

Give operators meaning for your types: `a + b` becomes `a.operator+(b)` or `operator+(a, b)`.

```cpp
class Money {
    long paise;
public:
    Money(long rupees = 0, long p = 0) : paise(rupees * 100 + p) {}
    Money operator+(const Money& o) const;        // a + b  → new object, const function
    Money& operator+=(const Money& o);            // a += b → modifies a, returns *this
    bool operator==(const Money& o) const;
    bool operator<(const Money& o) const;
    Money& operator++();                          // prefix  ++m: increment, return self by reference
    Money  operator++(int);                       // postfix m++: dummy int, return OLD value by copy
    friend ostream& operator<<(ostream&, const Money&);    // cout << m
    friend Money operator*(int k, const Money& m);         // 3 * m (int on the left → non-member)
};
```
Output: `a + b` → `Rs 16.25`; `c++` → `Rs 1.00 then Rs 2.00`; `++c` → `Rs 3.00`; `3 * b` → `Rs 17.25`.

Rules worth knowing:
- **Member vs non-member:** if the left operand isn't your class (`cout << m`, `3 * m`), it must be a non-member (often a friend). Symmetric operators like `+` are often non-members so `5 + m` and `m + 5` both work.
- **Prefix vs postfix ++:** postfix takes a dummy `int` parameter to tell them apart; it must save and return a copy of the old value, so **prefix is cheaper** (use `++it` in loops).
- **Must be members:** `=`, `[]`, `()`, `->`.
- **Cannot be overloaded:** `::`, `.`, `.*`, `?:`, `sizeof`, `typeid`.
- You can't invent new operators, change precedence, or change the number of operands.
- Keep the meaning natural (`+` should add).

---

## 4. Run-time polymorphism: virtual functions (`c_virtual.cpp`)

Recall Lesson 4: through a base pointer, a non-virtual function is chosen by the **pointer type**. `virtual` makes it chosen by the **actual object type**.

```cpp
class Shape {
public:
    double areaNV() const { return 0; }               // non-virtual
    virtual double area() const { return 0; }         // virtual
    virtual string name() const { return "Shape"; }
    virtual ~Shape() = default;
};
class Circle : public Shape {
    double r;
public:
    double areaNV() const { return 3.14159 * r * r; } // hides
    double area() const override { return 3.14159 * r * r; }   // overrides
    string name() const override { return "Circle"; }
};
Circle c(1);
Shape* p = &c;
p->areaNV();   // 0        ← static binding: Shape's version (pointer type)
p->area();     // 3.14159  ← dynamic binding: Circle's version (object type)
```
The payoff: one loop handles every shape, including shapes written later, without changing the loop.
```cpp
vector<unique_ptr<Shape>> shapes;   // Circle(2), Rect(3,4), Circle(0.5)
for (const auto& s : shapes) describe(*s);
```
```
Circle area=12.5664
Rect area=12
Circle area=0.785397
total=25.3518
```
### Conditions for run-time polymorphism (all three needed)
1. The base function is **`virtual`**.
2. The derived function has the **same signature** (same name, parameters, `const`ness; return type the same or covariant).
3. The call goes through a **base pointer or reference**. A base object **by value** is sliced and has no polymorphism: `Shape sliced = c; sliced.name()` → `Shape`.

`virtual` is inherited: once virtual in the base, the function is virtual in all derived classes, with or without the keyword.

### `override` and `final` (C++11)
```cpp
struct Base    { virtual void print(int) const; };
struct Derived : Base {
    void print(double) const;            // typo'd signature: silently a NEW function (hides Base::print)
    void print(double) const override;   // error: marked 'override', but does not override
};
```
Without `override`, `p->print(5)` silently calls `Base::print(int)`. **Always write `override`**: it turns a silent bug into a compile error.
`final` on a virtual function forbids further overriding; on a class, forbids inheriting.

---

## 5. Virtual destructors (`d_vdtor.cpp`) — top interview question

```cpp
struct BadBase  { ~BadBase(); };                      // NOT virtual
struct BadChild : BadBase { int* buf = new int[1000]; ~BadChild() { delete[] buf; } };
BadBase* b = new BadChild;
delete b;
```
Real output:
```
non-virtual dtor:
  BadBase dtor                       ← BadChild's destructor never ran: buffer leaked (formally undefined behaviour)
virtual dtor:
  GoodChild dtor (buffer freed)      ← child first
  GoodBase dtor                      ← then base
```
**Rule: if a class has any virtual function (i.e. is meant to be used through a base pointer), give it a `virtual` destructor.** `delete` through a base pointer then calls the right chain.
- Constructors **cannot** be virtual (the object's type isn't known/complete yet; the vptr is set up *during* construction). For "virtual construction", use a `clone()` virtual function or a factory (Lesson 8).

---

## 6. How it works: vtable and vptr (`e_vtable.cpp`)

- For each class with virtual functions, the compiler builds one **vtable**: a static array of function pointers to that class's versions of each virtual function.
- Each **object** of such a class gets a hidden **vptr** (virtual pointer) pointing at its class's vtable.
- A virtual call `p->area()` becomes: follow `p->vptr` → look up the `area` slot → call that function. That's why it picks the actual object's version.

```
Circle object               Circle vtable                 Rect vtable
+-----------+               +-----------------+           +-----------------+
| vptr  ----|-------------> | &Circle::area   |           | &Rect::area     |
| r = 2     |               | &Circle::name   |           | &Rect::name     |
+-----------+               | &Circle::~Circle|           | &Rect::~Rect    |
                            +-----------------+           +-----------------+
```
Facts:
- **Size:** `sizeof` NoVirtual = 4, OneVirtual = 16, ThreeVirtual = 16. One vptr per object (8 bytes on 64-bit, plus padding) **no matter how many** virtual functions; the table is per class, not per object.
- **Cost:** one extra pointer per object, an indirect call, and virtual calls usually can't be inlined.
- **One vtable per class**, shared by all its objects. If a derived class doesn't override a function, its vtable slot points at the base version.

### Virtual call inside a constructor
```
constructing Derived:
  in Base ctor: Base::hello          ← NOT Derived::hello
  in Derived ctor: Derived::hello
```
While the Base part is being built, the object *is* only a Base (the vptr points to Base's vtable), so a virtual call in a constructor (or destructor) does **not** reach the derived version. Don't rely on it.

### RTTI: `dynamic_cast` and `typeid`
```cpp
A* p = new B;
dynamic_cast<B*>(p);   // valid pointer (1)
dynamic_cast<C*>(p);   // nullptr (0): p is not really a C
typeid(*p) == typeid(B)   // 1
```
`dynamic_cast` is the **safe downcast**: it checks at run time using the vtable's type info, returns `nullptr` for pointers (throws `std::bad_cast` for references) on failure. It only works on polymorphic classes (at least one virtual function). Needing it often is a design smell: usually a virtual function should do the work instead.

---

## 7. Traps (`f_traps.cpp`)

**Default arguments are bound statically:**
```cpp
struct Base    { virtual void show(int x = 1) const; };
struct Derived : Base { void show(int x = 2) const override; };
Base* p = &d;
p->show();   // "Derived::show 1"  ← Derived's BODY, Base's DEFAULT
```
The function is chosen at run time, but the default value is chosen at compile time from the pointer type. Never give different defaults in overrides.

**Wrong signature = no override.** g++ warns (`-Woverloaded-virtual`): `'virtual void Base::print(int) const' was hidden`; `override` makes it an error.

---

## 8. Overloading vs overriding vs hiding

| | Overloading | Overriding | Hiding |
|---|---|---|---|
| Where | same scope | base + derived | base + derived |
| Signature | must differ | must match | same name (any signature) |
| `virtual` | not involved | required in base | base function non-virtual, or signature differs |
| Resolved | compile time | run time | compile time |
| Example | `add(int,int)`, `add(double,double)` | `Circle::area() override` | `ColorPrinter::print(const char*)` |

---

## Likely interview questions (with answers)

1. **What is polymorphism? Types?** One interface, many forms; compile-time (overloading, templates) and run-time (virtual functions).
2. **Overloading vs overriding?** Table in section 8.
3. **Can you overload on return type only?** No.
4. **Which operators can't be overloaded?** `::`, `.`, `.*`, `?:`, `sizeof`, `typeid`.
5. **Prefix vs postfix `++` overload?** Postfix takes a dummy `int` and returns the old value by copy; prefix returns `*this` by reference and is cheaper.
6. **Why is `operator<<` a non-member?** Left operand is `ostream`.
7. **What is a virtual function?** A member function resolved at run time by the object's actual type via the vtable.
8. **Early vs late binding?** Compile time from the static type vs run time from the dynamic type.
9. **Conditions for run-time polymorphism?** Virtual in base, same signature in derived, called via base pointer/reference.
10. **What are the vtable and vptr?** Per-class table of virtual function pointers; per-object hidden pointer to it.
11. **sizeof a class with 1 vs 10 virtual functions?** Same: one vptr per object.
12. **Why a virtual destructor?** So `delete basePtr` runs the derived destructor; otherwise leak/UB.
13. **Can a constructor be virtual?** No; use a virtual `clone()` or a factory.
14. **Calling a virtual function in a constructor?** Calls the version of the class currently being constructed, not the derived one.
15. **What does `override` do?** Compile error if the function doesn't actually override.
16. **`dynamic_cast` vs `static_cast`?** dynamic is checked at run time (nullptr/bad_cast on failure, needs a virtual function); static is unchecked.
17. **Default argument in a virtual function?** Taken from the static (pointer) type.
18. **Cost of virtual functions?** vptr per object, indirect call, no inlining.

## Practice (try before Lesson 6)

1. Write `Complex` with `+`, `-`, `*`, `==`, prefix/postfix `++` (add 1 to the real part), and `<<`.
2. Write `Employee` with virtual `salary()` and a virtual destructor; `Manager` (base + bonus) and `Intern` (stipend) override it. Store them in `vector<unique_ptr<Employee>>` and total the payroll. Then remove `virtual` from `salary()` and from the destructor, one at a time, and explain each change in output.
