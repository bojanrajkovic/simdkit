/**
 * Arithmetic on each element of an array. The second operand is either a single number, which
 * applies to every element, or an array with one element for each element of `a`. A number is
 * converted to the array's element type first. On an integer array, the number loses its fraction,
 * and a number outside the type's range becomes the nearest value in range.
 *
 * Every function writes the result to `out` when the caller passes one, and allocates the result
 * otherwise.
 * `out` can be `a` itself, but not another operand.
 */

import { cached, dtypeOf, operand, stream, type TypedArray } from "./lift.ts";

function arith(
  op:
    | "add"
    | "sub"
    | "mul"
    | "div"
    | "minimum"
    | "maximum"
    | "bitAnd"
    | "bitOr"
    | "bitXor"
    | "shiftLeft"
    | "shiftRight",
) {
  return <T extends TypedArray>(a: T, b: T | number, out?: T): T => {
    const dtype = dtypeOf(a);
    const plan = cached(`${op} ${dtype} ${typeof b}`, () =>
      stream(dtype)[op](operand("b", b)).store(),
    );

    return plan.run(a, { b }, out) as T;
  };
}

/** Returns `a + b` for each element. Integers wrap. */
export const add = arith("add");

/** Returns `a - b` for each element. Integers wrap. */
export const sub = arith("sub");

/** Returns `a * b` for each element. Integers wrap. */
export const mul = arith("mul");

/** Returns `a / b` for each element. The arrays must hold floats. */
export const div = arith("div");

/** Returns the smaller of `a` and `b` for each element. */
export const minimum = arith("minimum");

/** Returns the larger of `a` and `b` for each element. */
export const maximum = arith("maximum");

/**
 * Returns the bitwise AND of `a` and `b` for each element. The arrays must hold integers.
 * `bitAnd`, `bitOr`, and `bitXor` read a number as a bit pattern, so -1 sets every bit. To pass a
 * 64-bit pattern above 2^53, pass an array.
 */
export const bitAnd = arith("bitAnd");

/** Returns the bitwise OR of `a` and `b` for each element. The arrays must hold integers. */
export const bitOr = arith("bitOr");

/** Returns the bitwise XOR of `a` and `b` for each element. The arrays must hold integers. */
export const bitXor = arith("bitXor");

/**
 * Returns each element of `a` with its bits shifted left by `b`. The arrays must hold integers.
 * A shift uses `b` modulo the element's width in bits.
 */
export const shiftLeft = arith("shiftLeft");

/**
 * Returns each element of `a` with its bits shifted right by `b`. The arrays must hold integers.
 * The shift copies a signed element's sign bit into the vacated high bits and sets an unsigned
 * element's vacated bits to zero.
 */
export const shiftRight = arith("shiftRight");

/**
 * Returns each element rounded to the nearest integer, or toward positive infinity for a tie, as
 * `Math.round` does.
 */
export function round<T extends Float32Array | Float64Array>(a: T, out?: T): T {
  const dtype = dtypeOf(a);
  const plan = cached(`round ${dtype}`, () => stream(dtype).round().store());

  return plan.run(a, {}, out) as T;
}

/**
 * Returns the absolute value of each element. `abs` returns the lowest value of a signed integer
 * type unchanged.
 */
export function abs<T extends TypedArray>(a: T, out?: T): T {
  const dtype = dtypeOf(a);
  const plan = cached(`abs ${dtype}`, () => stream(dtype).abs().store());

  return plan.run(a, {}, out) as T;
}

/** Returns `x * a + b` for each element. */
export function mulAdd<T extends TypedArray>(x: T, a: T | number, b: T | number, out?: T): T {
  const dtype = dtypeOf(x);
  const plan = cached(`mulAdd ${dtype} ${typeof a} ${typeof b}`, () =>
    stream(dtype).mulAdd(operand("a", a), operand("b", b)).store(),
  );

  return plan.run(x, { a, b }, out) as T;
}
