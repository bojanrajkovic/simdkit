# simdkit

simdkit provides SIMD array primitives for JavaScript and TypeScript. The kernels are written in
Rust, and Node calls them through Node-API. They read and write typed arrays without copying.

## Plans

A plan describes one pass over an array: where the elements come from, the steps that change them,
and where the results go. The Rust core checks a plan once, then runs it any number of times.

```
source ──▶ step ──▶ step ──▶ … ──▶ sink
```

| Part   | Choices                                                                              |
| ------ | ------------------------------------------------------------------------------------ |
| Source | A whole array, or one run of elements from each fixed-size record                    |
| Steps  | Arithmetic, casts, byte shuffles, comparisons that set masks, mask logic, select, compact |
| Sink   | An array, a run in each record, packed mask bits, or reducers over windows           |

Elements are `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `f32`, or `f64`, in either byte
order.

A run passes the elements through the steps 1024 at a time, so the elements that a step works on
stay in the CPU's first-level cache. Each step is a plain loop. The compiler builds it once for
each CPU feature level (AVX2, AVX-512, NEON, and a baseline), and the process picks one level when
it starts.

A run checks every length before it reads or writes. A plan allocates its working memory when it's
created, and every run reuses that memory.

## Layout

- `crates/simdkit-core` contains the plan interpreter and the loops that its steps run.
- `crates/simdkit-node` contains all the Node-API code.
- `packages/simdkit` is the npm package. `napi build` writes the addon and its types there.

## Build and test

`mise install` installs Rust, Node, and pnpm.

```sh
pnpm install
cargo test
cargo bench
pnpm --filter simdkit build
```

## License

MIT or Apache-2.0, at your option.
