# simdkit

simdkit provides SIMD array primitives for JavaScript and TypeScript. The kernels are written in
Rust, and Node calls them through Node-API. They read and write typed arrays without copying.

This repository is a prototype. It has one kernel, implemented three ways so that a benchmark can
compare them.

## The decode kernel

`decode` reads runs of little-endian int16 samples out of fixed-size records and writes them to a
`Float64Array` as `physicalMin + (sample - digitalMin) * scale`. A sample outside
`digitalMin..digitalMax` decodes to NaN.

```ts
import { decode } from "simdkit";

// Each 6002-byte record holds 1500 samples of this signal, starting at byte 0.
const signal = {
  every: 6002,
  at: 0,
  count: 1500,
  digitalMin: -32768,
  digitalMax: 32767,
  physicalMin: -655.36,
  scale: 0.02,
};
const out = new Float64Array(records * signal.count);

try {
  decode("macerator", bytes, signal, out);
} catch (error) {
  // `decode` throws when `bytes` has fewer records than `out` has room for, or when
  // `out.length` isn't a multiple of `signal.count`.
  console.error(error);
}
```

The first argument picks the implementation:

| Name         | What runs                                                             |
| ------------ | --------------------------------------------------------------------- |
| `scalar`     | A plain Rust loop. The tests compare the other two with it.           |
| `macerator`  | Generic vectors from the `macerator` crate: AVX2, AVX-512, or NEON.   |
| `intrinsics` | Hand-written AVX2 and FMA. Runs the scalar loop on other CPUs.        |

## Layout

- `crates/simdkit-core` contains the kernels.
- `crates/simdkit-node` contains all the Node-API code. It converts typed arrays to slices and
  calls the core.
- `packages/simdkit` is the npm package. `napi build` writes the addon and its types there.

## Build and test

`mise install` installs Rust, Node, and pnpm.

```sh
pnpm install
cargo test
pnpm --filter simdkit build
```

## License

MIT or Apache-2.0, at your option.
