import assert from "node:assert/strict";
import { test } from "node:test";

import { add, maximum, mul, mulAdd } from "../src/arith.ts";
import { between, gt, isNaN } from "../src/compare.ts";
import { byteSwap, cast, shuffle } from "../src/convert.ts";
import { clmulFold } from "../src/gf2.ts";
import { max, min, sum } from "../src/reduce.ts";
import { compact, select } from "../src/select.ts";

test("arithmetic takes a number or an array as its second operand", () => {
  const a = new Float32Array([1, 2, 3]);

  assert.deepEqual(add(a, 10), new Float32Array([11, 12, 13]));
  assert.deepEqual(mul(a, new Float32Array([2, 3, 4])), new Float32Array([2, 6, 12]));
  assert.deepEqual(maximum(new Int16Array([-5, 5]), 0), new Int16Array([0, 5]));
  assert.deepEqual(mulAdd(a, 2, new Float32Array([1, 1, 1])), new Float32Array([3, 5, 7]));
});

test("a function writes to out, and out can be the input", () => {
  const a = new Int32Array([1, 2, 3]);

  assert.equal(add(a, 1, a), a);
  assert.deepEqual(a, new Int32Array([2, 3, 4]));
});

test("a function works on an array of 64-bit integers", () => {
  assert.deepEqual(add(new BigInt64Array([1n, -2n]), 5), new BigInt64Array([6n, 3n]));
  assert.equal(sum(new BigUint64Array([1n, 2n, 3n])), 6n);
});

test("a function throws TypeError when its arrays have different types", () => {
  assert.throws(() => add(new Float64Array(2), new Float32Array(4) as never), TypeError);
  assert.throws(() => add(new Float64Array(2), 1, new Float32Array(4) as never), TypeError);
  assert.throws(() => add([1, 2] as never, 1), TypeError);
  assert.throws(
    () => add(new BigInt64Array(2), 1n as never),
    /`b` must be a number or a typed array/,
  );
  assert.throws(() => clmulFold(new Float64Array(2) as never, [5n, 9n]), TypeError);
});

test("cast converts to another element type", () => {
  assert.deepEqual(cast(new Float64Array([1.9, -1.9, 300]), "u8"), new Uint8Array([1, 0, 255]));
});

test("byteSwap and shuffle rearrange bytes", () => {
  assert.deepEqual(byteSwap(new Uint16Array([0x1234, 0xabcd])), new Uint16Array([0x3412, 0xcdab]));
  assert.deepEqual(shuffle(new Uint8Array([1, 2, 3, 4]), [1, 0]), new Uint8Array([2, 1, 4, 3]));
});

test("comparisons return packed bits, lowest bit first", () => {
  const a = new Float64Array([1, 5, NaN, 7, 2, 9, 0, 3, 8]);

  assert.deepEqual(gt(a, 4), new Uint8Array([0b00101010, 0b1]));
  assert.deepEqual(between(a, 2, 7), new Uint8Array([0b10011010, 0b0]));
  assert.deepEqual(isNaN(a), new Uint8Array([0b00000100, 0b0]));
});

test("select and compact read a mask of packed bits", () => {
  const a = new Int32Array([10, 20, 30, 40]);
  const mask = gt(a, 15);

  assert.deepEqual(select(a, mask, -1), new Int32Array([-1, 20, 30, 40]));
  assert.deepEqual(compact(a, mask), new Int32Array([20, 30, 40]));
});

test("reducers return one value", () => {
  const a = new Float64Array([3, NaN, -2, 8]);

  assert.equal(sum(new Int16Array([1, 2, 3])), 6);
  assert.equal(min(a), -2);
  assert.equal(max(a), 8);
});

test("clmulFold returns a single 16-byte block unchanged", () => {
  const block = Uint8Array.from({ length: 16 }, (_, index) => index * 7);

  assert.deepEqual(clmulFold(block, [5n, 9n]), block);
});
