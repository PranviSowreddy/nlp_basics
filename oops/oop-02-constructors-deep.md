# OOP Lesson 2 (C++): Copy & Move Constructors, Deep Copy, Rule of 3/5/0, RAII

Code: `interview-prep/code/oop/l2/*.cpp` (compiled with g++ 13, `-std=c++17`; outputs below are real).

## 0. The six special member functions

The compiler can generate these for you:

| # | Function | Signature | Runs on |
|---|---|---|---|
| 1 | Default constructor | `T()` | `T a;` |
| 2 | Destructor | `~T()` | end of lifetime |
| 3 | Copy constructor | `T(const T&)` | `T b = a;` `T b(a);` (b is **new**) |
| 4 | Copy assignment | `T& operator=(const T&)` | `b = a;` (b **already exists**) |
| 5 | Move constructor | `T(T&&)` | `T b = std::move(a);`, from temporaries |
| 6 | Move assignment | `T& operator=(T&&)` | `b = std::move(a);`, `b = T(...)` |

The generated copy versions copy **member by member** (memberwise copy). For `int`, `string`, `vector`, that is fine. For a **raw pointer** it copies the address, not what it points to. That is the whole problem of this lesson.

---

## 1. Shallow copy (the most important idea in this lesson)

### What is it?
A **shallow copy** copies every data member exactly as it is. If a member is a **pointer**, it copies the **address**, not the data at that address. The compiler-generated copy constructor does exactly this (member-wise copy).

```cpp
class Student {
public:
    int age;
    int* marks;
    Student(int a, int m) { age = a; marks = new int(m); }
};
Student s1(20, 90);
Student s2 = s1;          // compiler's copy: s2.age = s1.age; s2.marks = s1.marks;
```
Memory after the copy:
```
s1: age = 20, marks = 0x100 ──┐
                              ├──► heap 0x100: 90   (ONE allocation, shared)
s2: age = 20, marks = 0x100 ──┘
```
`age` is fine (each object has its own int). `marks` is the problem: both objects point to the **same** heap memory.

### Why is it dangerous?
**Problem 1, aliasing:** changing one object changes the other.
```cpp
*s2.marks = 50;
cout << *s1.marks;   // 50, because s1 and s2 share the memory
```
**Problem 2, double deletion** (the serious one), once the class has a destructor:
```cpp
~Student() { delete marks; }
Student s1(90);
Student s2 = s1;
}   // s2's destructor deletes 0x100, then s1's destructor deletes 0x100 AGAIN → undefined behaviour
```
Real output of the same bug with a string buffer (`a_shallow.cpp`):
```
0x55afc35d72b0 0x55afc35d72b0        ← both objects hold the same address
Jello                                ← changed through b, seen through a
free(): double free detected in tcache 2
Aborted
```
**Problem 3, dangling pointer:** if one object dies first, the other still points at freed memory.

### Deep copy: the fix
Write your own copy constructor that allocates **new** memory and copies the **value**:
```cpp
Student(const Student& other) : age(other.age), marks(new int(*other.marks)) {}
```
```
s1: marks = 0x100 ──► 90
s2: marks = 0x200 ──► 90     (two independent allocations)
```
Now `*s2.marks = 50` leaves `*s1.marks` at 90, and each destructor frees its own memory (tested: prints `90 50 20`).
Note: once you write a copy constructor, **you must copy every member yourself**. A common slip is `Student(const Student& o) { marks = new int(*o.marks); }`, which forgets `age`, leaving it uninitialised (garbage).

### Shallow vs deep in one table
| | What gets copied | Memory |
|---|---|---|
| Shallow copy | the pointer address | two pointers, **one** memory location |
| Deep copy | the pointed-to data, into new memory | two pointers, **two** memory locations |

Shallow copy is only correct when the class has no owning pointers (only `int`, `string`, `vector`...), which is why the Rule of Zero (section 7) works.

### Quick quiz
```cpp
int* a = new int(10);
int* b = a;
*b = 25;
cout << *a;
```
Prints **25**: `b = a` copies the address, so `a` and `b` point to the same int. This is shallow copy in its smallest form.

---

## 2. Copy constructor and deep copy (`b_rule3.cpp`)

```cpp
MyString(const MyString& o) : len(o.len) {
    data = new char[len + 1];      // new buffer for THIS object
    strcpy(data, o.data);          // copy the characters, not the pointer
}
```
Output: `hello Jello` → changing `b` no longer touches `a`.

**Why must the parameter be a reference (`const MyString&`)?** If it were by value, `MyString(MyString o)`, passing the argument would itself need a copy, which calls the copy constructor, which needs a copy... **infinite recursion**. The compiler rejects it.
**Why `const`?** You don't modify the source, and it lets you copy from `const` objects and temporaries.

### When is the copy constructor called? (`c_when.cpp`)
| Code | Copy ctor? |
|---|---|
| `Point q = p;` | yes (initialisation, despite the `=`) |
| `Point r(p);` | yes |
| `byValue(p)` (parameter by value) | yes |
| `byRef(p)` (`const Point&`) | **no** |
| `v.push_back(p)` | yes (vector stores its own copy) |
| `q = p;` (q already exists) | **no**: that's **copy assignment** |
| returning a local by value | usually **no** (copy elision, section 6) |

Real output prints `copy` for cases 1, 2, 3, 5 and nothing for 4 and 6. **Tip:** pass objects as `const T&` to avoid copies.

---

## 3. Copy assignment operator

`b = a;` when `b` already holds data. It must: (1) handle `a = a`, (2) free `b`'s old memory, (3) deep-copy, (4) return `*this` for chaining (`x = y = z`).

```cpp
MyString& operator=(const MyString& o) {
    if (this != &o) {                        // 1. self-assignment check
        char* fresh = new char[o.len + 1];   // allocate FIRST: if new throws, *this is untouched
        strcpy(fresh, o.data);
        delete[] data;                       // 2. free old buffer
        data = fresh; len = o.len;           // 3. take the copy
    }
    return *this;                            // 4. allow chaining
}
```
Without the self-check, `a = a` would `delete[] data` and then copy from the freed buffer.
Alternative idiom: **copy-and-swap**: `MyString& operator=(MyString o) { swap(data, o.data); swap(len, o.len); return *this; }` (the by-value parameter makes the copy; the old data dies with `o`). Self-assignment safe and exception safe in 3 lines.

**Copy constructor vs copy assignment** (top interview question): the constructor creates a **new** object, so there's nothing to free; assignment overwrites an **existing** one, so it must free old resources and handle self-assignment.

---

## 4. Rule of Three

> If a class needs a user-defined **destructor**, **copy constructor**, or **copy assignment operator**, it almost certainly needs **all three**.

Reason: needing one means the class manages a resource (heap memory, file, socket) by hand, and the generated versions of the other two will mishandle it (double free, leak).

---

## 5. Move semantics (C++11)

### lvalues and rvalues
- **lvalue:** has a name/address, persists: `a`, `v[0]`, `*p`.
- **rvalue:** a temporary about to die: `MyString("temp")`, `x + y`, the return value of `make()`.
- `T&` binds to lvalues; `T&&` (rvalue reference) binds to rvalues.

Copying a temporary is wasteful: allocate, copy, then the temporary frees its buffer anyway. **Moving steals** the buffer instead.

### Move constructor and move assignment
```cpp
MyString(MyString&& o) noexcept : data(o.data), len(o.len) {   // take the pointer
    o.data = nullptr; o.len = 0;                                // leave source empty but valid
}
MyString& operator=(MyString&& o) noexcept {
    if (this != &o) {
        delete[] data;                       // free my old buffer
        data = o.data; len = o.len;          // steal
        o.data = nullptr; o.len = 0;
    }
    return *this;
}
```
Cost: copying a pointer and an int, O(1), regardless of string length. Copy is O(n).

Why null out the source? Its destructor still runs; `delete[] nullptr` is safe, deleting the stolen buffer would be a double free.

### `std::move`
`std::move(a)` does **not move anything**. It is just a cast to `T&&`, which says "I'm done with `a`, you may steal from it." The move constructor does the stealing. After moving, `a` is in a **valid but unspecified** state (here: empty). You may destroy it or assign to it; don't read from it.

### Why `noexcept`?
`std::vector`, when it grows, will only **move** elements into the new buffer if the move constructor is `noexcept`; otherwise it **copies** them (to keep the strong exception guarantee). Forgetting `noexcept` silently makes vector resizing slow.

### Full trace of `b_rule3.cpp` (real output)
```
--- copy ctor
ctor(hello)                 MyString a("hello");
copy ctor(hello)            MyString b = a;
hello Jello                 b.set(0,'J') → deep copy, a unchanged
--- copy assign
ctor(world)                 MyString c("world");
copy assign(hello)          c = a;
--- move ctor
move ctor(hello)            MyString d = std::move(a);
a=null d=hello              a was emptied
--- move assign
ctor(temp)                  temporary MyString("temp")
move assign(temp)           c = <temporary>  → moved, not copied
dtor(null)                  the emptied temporary dies at the ;
--- elision
ctor(elided)                MyString e = make("elided"); → no copy, no move
--- end
dtor(elided)  dtor(hello)  dtor(temp)  dtor(Jello)  dtor(null)    ← e, d, c, b, a: reverse order
```

---

## 6. Copy elision / RVO

```cpp
MyString make(const char* s) { return MyString(s); }
MyString e = make("elided");     // prints only ctor(elided)
```
The compiler builds the object **directly in `e`'s memory**; no copy or move constructor runs. Since C++17 this is **guaranteed** when returning a temporary (prvalue). Returning a named local (`MyString t(s); return t;`, NRVO) is usually elided too, and if not, it's moved automatically. So: **return by value freely; don't write `return std::move(local);`** (it can block elision).

---

## 7. Rule of Five and Rule of Zero

- **Rule of Five (C++11):** if you define any of destructor / copy ctor / copy assignment / move ctor / move assignment, think about all five. Declaring a destructor or copy operation suppresses the implicit move operations, so your class silently falls back to copying.
- **Rule of Zero (the modern best practice):** don't manage raw resources in ordinary classes at all. Use members that manage themselves (`std::string`, `std::vector`, `std::unique_ptr`), and write **none** of the five; the generated ones are correct.

```cpp
class Playlist {                         // e_rule0.cpp
    string name;
    vector<string> songs;
    unique_ptr<int> plays = make_unique<int>(0);
public:
    Playlist(string n) : name(n) {}
};
Playlist q = std::move(p);   // generated move works → prints "2 0"
// Playlist r = q;           // error: unique_ptr can't be copied, so Playlist's copy is deleted
```
Only low-level "resource owner" classes (your own string, a file handle) should follow the Rule of Five.

---

## 8. `= default`, `= delete`, `explicit` (`d_explicit_delete.cpp`)

- `T() = default;` ask for the compiler-generated version explicitly.
- `T(const T&) = delete;` forbid it. Used for **non-copyable** types (file handles, mutexes, `unique_ptr`, Singleton). Trying gives "use of deleted function".
- **`explicit`** on a one-argument constructor blocks **implicit conversions**:
```cpp
class Meters { public: explicit Meters(double v); };
void run(Meters m);
run(Meters(5));   // OK
// run(5);        // error: no implicit int → Meters

class Implicit { public: Implicit(int) {} };
void take(Implicit);
take(42);         // compiles silently: 42 converted to Implicit (often a bug)
```
Rule of thumb: mark single-argument constructors `explicit` unless the conversion is genuinely natural.

---

## 9. RAII (Resource Acquisition Is Initialization)

The single most important C++ idiom:
> **Acquire a resource in the constructor, release it in the destructor.** Tie the resource's lifetime to an object's lifetime.

```cpp
class FileHandle {
    FILE* f;
public:
    explicit FileHandle(const char* path) : f(fopen(path, "w")) {}
    ~FileHandle() { if (f) fclose(f); }
    FileHandle(const FileHandle&) = delete;              // copying would close the file twice
    FileHandle& operator=(const FileHandle&) = delete;
};
{
    FileHandle fh("/tmp/oop_demo.txt");
    fh.write("hi");
}   // "file closed" printed here automatically
```
Why it matters: destructors of stack objects run **even when an exception is thrown** (stack unwinding), so you can never forget to free, close, or unlock. No `finally` needed in C++.
Examples in the standard library: `std::string`/`std::vector` (memory), `std::unique_ptr`/`std::shared_ptr` (heap objects), `std::lock_guard` (mutex), `std::fstream` (files).

---

## Likely interview questions (with answers)

1. **Shallow vs deep copy?** Shallow copies pointer values (objects share memory → aliasing, double free); deep copies the pointed-to data into new memory.
2. **When do you need a user-defined copy constructor?** When the class owns a resource via a raw pointer/handle.
3. **Why is the copy constructor's parameter a reference?** By value would need a copy to pass the argument → infinite recursion.
4. **Copy constructor vs assignment operator?** New object vs existing object; assignment must free old data, check self-assignment, return `*this`.
5. **Why check `this != &other`?** `a = a` would free the buffer before copying from it.
6. **Rule of Three / Five / Zero?** Three: dtor + copy ctor + copy assign together. Five: plus move ctor + move assign. Zero: use RAII members and write none.
7. **What does `std::move` do?** Only casts to an rvalue reference; the move constructor/assignment does the actual transfer.
8. **State of a moved-from object?** Valid but unspecified; can be destroyed or reassigned.
9. **Why mark move operations `noexcept`?** So `std::vector` moves instead of copies when reallocating.
10. **What is copy elision / RVO?** The compiler constructs the return value directly in the caller's object; guaranteed for returned temporaries since C++17.
11. **What does `explicit` do?** Prevents implicit conversions through a single-argument constructor.
12. **How do you make a class non-copyable?** `= delete` the copy constructor and copy assignment.
13. **What is RAII?** Acquire in constructor, release in destructor; exception-safe resource management.
14. **When is the copy constructor called?** Initialising from another object, pass by value, return by value (if not elided), storing in containers.

## Practice (try before Lesson 3)

Write a `DynamicArray` class (an `int*` plus a size) with: a constructor taking a size, the full Rule of Five with print statements, and `operator[]`. In `main`: copy-construct, copy-assign, move-construct with `std::move`, push it into a `std::vector`, and predict every print before running. Then delete the copy constructor and see which lines stop compiling.
