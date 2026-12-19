import assert from "node:assert/strict";
import { test } from "node:test";

import { fillPattern } from "../src/move.ts";

test("fillPattern repeats the pattern and cuts the last copy short", () => {
  const out = fillPattern(new Uint8Array(11), new Uint8Array([1, 2, 3]));

  assert.deepEqual(out, new Uint8Array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2]));
});

test("fillPattern uses the start of a pattern that is longer than out", () => {
  assert.deepEqual(
    fillPattern(new Float64Array(2), new Float64Array([1.5, 2.5, 3.5])),
    new Float64Array([1.5, 2.5]),
  );
});

test("fillPattern throws RangeError for an empty pattern", () => {
  assert.throws(() => fillPattern(new Uint8Array(4), new Uint8Array()), RangeError);
});
