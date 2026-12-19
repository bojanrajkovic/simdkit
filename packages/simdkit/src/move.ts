/** Functions that copy elements from one place to another without changing them. */

import type { Arrays, DType } from "./plan.ts";

/**
 * Fills `out` with copies of `pattern`, one after another, and returns `out`. The last copy is cut
 * short when `out.length` isn't a multiple of `pattern.length`.
 *
 * Use it to write the bytes that every fixed-size record shares, before a `storeRuns` plan
 * writes the bytes that differ.
 *
 * Throws a `RangeError` when `pattern` is empty and `out` isn't.
 */
export function fillPattern<T extends Arrays[DType]>(out: T, pattern: T): T {
  if (out.length === 0) {
    return out;
  }

  if (pattern.length === 0) {
    throw new RangeError("an empty pattern can't fill an array");
  }

  let filled = Math.min(pattern.length, out.length);

  out.set(pattern.subarray(0, filled) as never);

  // Each pass copies everything written so far, so the filled length doubles. The filled length
  // stays a multiple of the pattern's length, so each copy continues the pattern. In the last
  // pass, `copyWithin` stops at the end of `out`.
  while (filled < out.length) {
    out.copyWithin(filled, 0, filled);
    filled *= 2;
  }

  return out;
}
