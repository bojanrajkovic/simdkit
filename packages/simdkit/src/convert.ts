/**
 * Functions that change how an array's elements are stored: their type or their byte order.
 *
 * Every function writes the result to `out` when the caller passes one, and allocates the result
 * otherwise. `out` can be `a` itself when an element of the result takes no more bytes than an
 * element of `a`.
 */

import type { Arrays, DType } from "./plan.ts";
import { cached, dtypeOf, stream, type TypedArray } from "./lift.ts";

/**
 * Converts each element to the element type `to`. The result matches what a typed array stores
 * for the same number, except that a float outside an integer type's range becomes the nearest
 * value in range. NaN becomes 0, as it does in a typed array.
 */
export function cast<D extends DType>(a: TypedArray, to: D, out?: Arrays[D]): Arrays[D] {
  const dtype = dtypeOf(a);
  const plan = cached(`cast ${dtype} ${to}`, () => stream(dtype).cast(to).store());

  return plan.run(a, {}, out) as Arrays[D];
}

/**
 * Rearranges the bytes within each group of `order.length` bytes: byte `i` of the result is byte
 * `order[i]` of the group. `order.length` must be a power of two from 1 to 16 and a multiple of
 * the element size.
 */
export function shuffle<T extends TypedArray>(a: T, order: readonly number[], out?: T): T {
  const dtype = dtypeOf(a);
  const plan = cached(`shuffle ${dtype} ${order.join()}`, () =>
    stream(dtype).shuffle(order).store(),
  );

  return plan.run(a, {}, out) as T;
}

/** Reverses the bytes of each element. */
export function byteSwap<T extends TypedArray>(a: T, out?: T): T {
  const dtype = dtypeOf(a);
  const plan = cached(`byteSwap ${dtype}`, () => stream(dtype).byteSwap().store());

  return plan.run(a, {}, out) as T;
}
