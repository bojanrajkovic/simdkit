/**
 * Functions that choose elements with a mask. A mask is packed bits: one bit for each element,
 * lowest bit first, as the functions of `simdkit/compare` return it.
 *
 * Every function writes the result to `out` when the caller passes one, and allocates the result
 * otherwise.
 * `out` can be `a` itself.
 */

import { input } from "./plan.ts";
import { cached, dtypeOf, operand, stream, type TypedArray } from "./lift.ts";

/** Keeps the elements where `mask` is set, and replaces the others with `otherwise`. */
export function select<T extends TypedArray>(
  a: T,
  mask: Uint8Array,
  otherwise: T | number,
  out?: T,
): T {
  const dtype = dtypeOf(a);
  const plan = cached(`select ${dtype} ${typeof otherwise}`, () =>
    stream(dtype)
      .loadMask(input("mask"))
      .as("mask")
      .select("mask", operand("otherwise", otherwise))
      .store(),
  );

  return plan.run(a, { mask, otherwise }, out) as T;
}

/**
 * Returns the elements where `mask` is set, in their original order. `out` must be at least as
 * long as `a`. `compact` can also overwrite the elements of `out` that follow the ones it returns.
 */
export function compact<T extends TypedArray>(a: T, mask: Uint8Array, out?: T): T {
  const dtype = dtypeOf(a);
  const plan = cached(`compact ${dtype}`, () =>
    stream(dtype).loadMask(input("mask")).as("mask").compact("mask").store(),
  );

  return plan.run(a, { mask }, out) as T;
}
