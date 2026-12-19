/**
 * Comparisons of each element of an array. Each function returns a mask as packed bits: one bit
 * for each element, lowest bit first. `select` and `compact` from `simdkit/select` read a mask in
 * this form. A number operand is converted to the array's element type first, as the functions of
 * `simdkit/arith` convert it.
 *
 * Every function writes the result to `out` when the caller passes one, and allocates the result
 * otherwise.
 */

import { cached, dtypeOf, operand, stream, type TypedArray } from "./lift.ts";

function compare(op: "lt" | "gt" | "eq") {
  return <T extends TypedArray>(a: T, b: T | number, out?: Uint8Array): Uint8Array => {
    const dtype = dtypeOf(a);
    const plan = cached(`${op} ${dtype} ${typeof b}`, () =>
      stream(dtype)[op](operand("b", b)).as("mask").storeMask("mask"),
    );

    return plan.run(a, { b }, out) as Uint8Array;
  };
}

/** Sets a bit where `a < b`. A comparison with NaN is false. */
export const lt = compare("lt");

/** Sets a bit where `a > b`. A comparison with NaN is false. */
export const gt = compare("gt");

/** Sets a bit where `a == b`. A comparison with NaN is false. */
export const eq = compare("eq");

/** Sets a bit where `low <= a <= high`. */
export function between<T extends TypedArray>(
  a: T,
  low: T | number,
  high: T | number,
  out?: Uint8Array,
): Uint8Array {
  const dtype = dtypeOf(a);
  const plan = cached(`between ${dtype} ${typeof low} ${typeof high}`, () =>
    stream(dtype).between(operand("low", low), operand("high", high)).as("mask").storeMask("mask"),
  );

  return plan.run(a, { low, high }, out) as Uint8Array;
}

/** Sets a bit where the element is NaN. An integer is never NaN. */
export function isNaN(a: TypedArray, out?: Uint8Array): Uint8Array {
  const dtype = dtypeOf(a);
  const plan = cached(`isNaN ${dtype}`, () => stream(dtype).isNaN().as("mask").storeMask("mask"));

  return plan.run(a, {}, out) as Uint8Array;
}
