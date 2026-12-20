# simdkit

simdkit provides SIMD array primitives for JavaScript and TypeScript. The kernels are written in
Rust, and Node calls them through Node-API. They read and write typed arrays without copying.

## Install

```sh
npm install simdkit
```

The package includes prebuilt addons for Linux on x64 and arm64, with glibc or musl, and for
macOS on arm64. On any other platform, importing a simdkit module throws an error. The package
requires Node 24 or later, and it also loads in Bun and Deno.

## Use

Build a plan once, then run it as often as you like. This plan decodes EDF samples: it reads a run
of little-endian int16 from each record, scales the samples to float64, and replaces samples
outside the valid range with NaN.

```ts
import { plan } from "simdkit/plan";

const decode = plan()
  .loadRuns("i16", { every: "recordBytes", at: "offset", count: "samplesPerRecord" })
  .between("digitalMin", "digitalMax")
  .as("valid")
  .cast("f64")
  .sub("digitalMin")
  .mul("scale")
  .add("physicalMin")
  .select("valid", NaN)
  .store();

const signal = {
  recordBytes: 6002,
  offset: 0,
  samplesPerRecord: 1500,
  digitalMin: -32768,
  digitalMax: 32767,
  physicalMin: -655.36,
  scale: 0.02,
};

try {
  const samples = decode.run(bytes, signal);
} catch (error) {
  // `run` throws a RangeError when the layout doesn't fit in a record.
  console.error(error);
}
```

A string in a step is the name of a number that you pass to each run. TypeScript rejects a `run`
call that omits one of those names. A number in a step is fixed in the plan. `input("name")` is the
name of an array that you pass to each run. The array has one element for each element the plan
reads.

### Output

`run` takes an optional output array as its third argument.

- Without an output array, `run` allocates an array of the exact size and returns it.
- With an output array, `run` writes to that array and returns the part it wrote. The array can be
  longer than the run needs, so you can reuse one array for runs of different sizes.

Pass an output array in a hot loop. On the EDF decode above, allocating the result takes longer
than decoding it. A run into a reused array is about three times as fast as a run that allocates.

An output can start at the same byte as the input when each element of the result takes no more
bytes than an element of the input. `run` throws a `RangeError` for any other overlap between an
output and an array it reads, and for an output that is too short. It throws a `TypeError` for an
array backed by a `SharedArrayBuffer`.

A plan with a `compact` step needs room for every element it reads, because the run checks the
output's length before it knows how many elements the step keeps.

### Functions

To run one step over one array, call the function for that step. Each function builds a one-step plan on its first
call and reuses it afterwards.

```ts
import { add } from "simdkit/arith";
import { gt } from "simdkit/compare";
import { compact } from "simdkit/select";

try {
  const celsius = add(kelvin, -273.15, scratch); // `kelvin` is a Float64Array; writes to `scratch`
  const warm = compact(celsius, gt(celsius, 30)); // allocates the result
} catch (error) {
  // A function throws a RangeError when `scratch` is too short, and a TypeError when its
  // arrays have different element types.
  console.error(error);
}
```

| Import            | Functions                                                                        |
| ----------------- | -------------------------------------------------------------------------------- |
| `simdkit/arith`   | `add`, `sub`, `mul`, `div`, `round`, `abs`, `mulAdd`, `minimum`, `maximum`, `bitAnd`, `bitOr`, `bitXor`, `shiftLeft`, `shiftRight` |
| `simdkit/convert` | `cast`, `shuffle`, `byteSwap`                                                    |
| `simdkit/compare` | `lt`, `gt`, `eq`, `between`, `isNaN`, which return a mask                        |
| `simdkit/mask`    | `and`, `or`, `not`, which combine masks                                          |
| `simdkit/select`  | `select`, `compact`, which read a mask                                           |
| `simdkit/reduce`  | `sum`, `min`, `max`                                                              |
| `simdkit/gf2`     | `clmulFold`                                                                      |
| `simdkit/move`    | `fillPattern`                                                                    |

A mask is a `Uint8Array` of packed bits: one bit for each element, lowest bit first.

Every function that returns an array takes an optional output array as its last argument, and
handles it as `run` handles an output array. The second operand of an arithmetic or comparison
function is a number, or an array with one element for each element of the first operand. A
number is converted to the array's element type first, so `mul(int16Array, 0.1)` multiplies by 0.

`fillPattern(out, pattern)` fills an array with copies of a pattern. Use it to write the bytes
that every fixed-size record shares, before `storeRuns` plans write the fields that differ.

Use a plan when a result passes through more than one step. A plan runs all its steps over each
small part of the array while that part is in the CPU's cache, and it allocates no array between
steps.

### Recipes

[docs/recipes.md](docs/recipes.md) shows how to combine these steps into larger jobs:

- decoding scaled samples from fixed-size records
- finding the lowest and highest sample of each bucket
- smoothing a signal with a moving average
- computing a CRC
- encoding rows with nullable fields
- reordering the channels of pixels and converting pixels to greyscale
- filtering the rows of a PNG image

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

A run passes the elements through the steps a few kilobytes at a time, so the elements that a step
works on stay in the CPU's first-level cache. Each step is a plain loop. The compiler builds it once for
each CPU feature level (AVX-512, AVX2, SSE4.2, NEON, and plain scalar code), and the process picks
one level when it starts. `capabilities()` from `simdkit/capabilities` returns that level.

A run checks every length before it reads or writes. A plan allocates its working memory when it's
created, and every run reuses that memory.

## Layout

- `crates/simdkit-core` contains the plan interpreter and the loops that its steps run.
- `crates/simdkit-node` contains all the Node-API code.
- `packages/simdkit` is the npm package. It contains the TypeScript plan builder, and `napi build`
  writes the addon there.

## Build and test

`mise install` installs Rust, Node, pnpm, Bun, and Deno.

```sh
pnpm install
cargo test
cargo bench
pnpm --filter simdkit build
pnpm --filter simdkit test
pnpm format
pnpm lint
```

Bun and Deno load the same addon as Node. To test in Bun and Deno, run `bun test` and
`deno test --allow-all --no-check test/` in `packages/simdkit`.

## Package

The Package workflow builds the addon for Linux on x64 and arm64, with glibc and with musl, and
for macOS on arm64. It tests each addon and packs it into its own npm package, such as
`simdkit-linux-x64-gnu`. The `simdkit` package lists these packages as optional dependencies, so
npm downloads only the addon that matches the host.

A manual run uploads the packages' tarballs as a workflow artifact. A run for a `v*` tag also
attaches the tarballs to the tag's GitHub release and publishes them to npm. On npm, each
package's trusted publisher is this workflow running in the `npm` environment, so the publish job
authenticates with its GitHub identity token in place of a stored npm token.

The Release workflow runs Release Please, which reads the commits on `main` and keeps open a pull
request that bumps the version. When that pull request merges, Release Please creates the
`v<version>` tag and the GitHub release.

The Package workflow attests the tarballs only when the repository is public, because GitHub rejects an
attestation for a private repository that a user owns. Verify an attested tarball with
`gh attestation verify <file> --repo <owner>/<repo>`.

## License

MIT or Apache-2.0, at your option.
