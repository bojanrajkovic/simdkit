/** Arithmetic on polynomials over GF(2), the field with two elements. */

import { cached, dtypeOf, stream } from "./lift.ts";

/**
 * Folds `bytes` to 16 bytes that have the same CRC remainder, which is the slow part of a CRC. It
 * reads `bytes` as a polynomial over GF(2), with the highest powers of `x` in the first byte. The
 * 16 bytes it returns leave the same remainder as `bytes` when divided by the generator
 * polynomial `P`. `k` is `[x^192 mod P, x^128 mod P]`. `bytes.length` must be a multiple of 16.
 *
 * `clmulFold` writes the result to `out` when the caller passes one, and allocates the result
 * otherwise.
 */
export function clmulFold(
  bytes: Uint8Array,
  k: readonly [bigint, bigint],
  out?: Uint8Array,
): Uint8Array {
  if (dtypeOf(bytes) !== "u8") {
    throw new TypeError("`bytes` must be a Uint8Array");
  }

  const plan = cached(`clmulFold ${k.join()}`, () =>
    stream("u8").reduce({ out: { clmulFold: k } }),
  );

  return (plan.run(bytes, {}, out === undefined ? undefined : { out }) as { out: Uint8Array }).out;
}
