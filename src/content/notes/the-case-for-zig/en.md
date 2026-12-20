---
title: The case for Zig
description: "What makes Zig interesting to me: explicit allocation, safety checks, and generics without a separate language for them."
published: 2026-12-20
category: Engineering
tags:
  - zig
lang: en
translationKey: the-case-for-zig
---

What draws me to Zig is not that it makes low-level work disappear. It's that decisions about memory, safety, and when code runs are visible in the code.

**You choose how to allocate.** Zig doesn't require a garbage collector, and functions that need to allocate can take an allocator from the caller. A parser, for example, can use an arena when the caller wants to free everything at once, without the parser having to choose that policy itself. The trade-off is that you still have to understand who owns the memory and how long it needs to live.

**Safety checks catch some mistakes, not all of them.** If Zig can tell at compile time that an index is out of bounds, it can reject the code. When the index is only known at runtime, safety-enabled builds check it as the program runs. That's useful, but it isn't a guarantee against undefined behavior or mistakes like using memory after it's been freed.

**`comptime` gives you generics without a separate syntax for them.** A function can take a type at compile time and return a struct specialized for that type. The struct can define methods alongside its fields, so you can give a custom type a useful interface without needing classes.

That feels like a good trade when I want control over the cost of an abstraction and I'm willing to be responsible for the details. The [Zig language reference](https://ziglang.org/documentation/master/) goes deeper into each of these choices.
