/**
 * Functions that reduce an array to one value. To reduce each window of an array, build a plan
 * with `per`.
 */

import { cached, dtypeOf, stream, type TypedArray } from "./lift.ts";

function reduce(op: "sum" | "min" | "max") {
  return <T extends TypedArray>(a: T): T[number] => {
    const dtype = dtypeOf(a);
    const plan = cached(`${op} ${dtype}`, () => stream(dtype)[op]());

    return (plan.run(a, {}) as T)[0]!;
  };
}

/**
 * Adds up the elements. Integers wrap. A float sum can differ in its last bits from the sum that
 * a sequential loop computes. The sum of an empty array is 0.
 */
export const sum = reduce("sum");

/**
 * Returns the smallest element, skipping NaN. For an empty array, it returns the highest value of
 * the element type.
 */
export const min = reduce("min");

/**
 * Returns the largest element, skipping NaN. For an empty array, it returns the lowest value of
 * the element type.
 */
export const max = reduce("max");
