/**
 * Functions that combine masks. A mask is a `Uint8Array` of packed bits, one bit for each element,
 * lowest bit first. The functions in `simdkit/compare` return masks in this format.
 *
 * Every function writes the result to `out` when the caller passes one, and allocates the result
 * otherwise. `out` can be `a` itself, but not `b`.
 */

import { bitAnd, bitOr, bitXor } from "./arith.ts";
import { dtypeOf } from "./lift.ts";

function mask(name: string, bytes: Uint8Array): Uint8Array {
  if (dtypeOf(bytes) !== "u8") {
    throw new TypeError(`\`${name}\` must be a Uint8Array`);
  }

  return bytes;
}

/** Returns the mask of bits that are set in both `a` and `b`. `b` must be as long as `a`. */
export function and(a: Uint8Array, b: Uint8Array, out?: Uint8Array): Uint8Array {
  return bitAnd(mask("a", a), mask("b", b), out);
}

/** Returns the mask of bits that are set in `a`, in `b`, or in both. `b` must be as long as `a`. */
export function or(a: Uint8Array, b: Uint8Array, out?: Uint8Array): Uint8Array {
  return bitOr(mask("a", a), mask("b", b), out);
}

/**
 * Returns the mask of bits that are clear in `a`. When the mask's element count isn't a multiple
 * of 8, `not` also sets the unused bits of the last byte. `select` and `compact` ignore those
 * bits.
 */
export function not(a: Uint8Array, out?: Uint8Array): Uint8Array {
  return bitXor(mask("a", a), 0xff, out);
}
