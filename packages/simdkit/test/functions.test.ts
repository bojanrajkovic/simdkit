import assert from "node:assert/strict";
import { test } from "node:test";

import {
  abs,
  add,
  bitAnd,
  bitOr,
  bitXor,
  div,
  maximum,
  mul,
  mulAdd,
  round,
  shiftLeft,
  shiftRight,
} from "../src/arith.ts";
import { between, gt, isNaN } from "../src/compare.ts";
import { byteSwap, cast, shuffle } from "../src/convert.ts";
import { clmulFold } from "../src/gf2.ts";
import { and, not, or } from "../src/mask.ts";
import { max, min, sum } from "../src/reduce.ts";
import { compact, select } from "../src/select.ts";

test("arithmetic takes a number or an array as its second operand", () => {
  const a = new Float32Array([1, 2, 3]);

  assert.deepEqual(add(a, 10), new Float32Array([11, 12, 13]));
  assert.deepEqual(mul(a, new Float32Array([2, 3, 4])), new Float32Array([2, 6, 12]));
  assert.deepEqual(maximum(new Int16Array([-5, 5]), 0), new Int16Array([0, 5]));
  assert.deepEqual(mulAdd(a, 2, new Float32Array([1, 1, 1])), new Float32Array([3, 5, 7]));
});

test("round matches Math.round, including ties, negative zero, and large values", () => {
  const values = [
    0.5,
    1.5,
    2.5,
    -0.5,
    -1.5,
    -2.5,
    0.49999999999999994,
    -0.49999999999999994,
    0,
    -0,
    -0.2,
    1.4999999999999998,
    2 ** 52 + 1,
    -(2 ** 52) - 1,
    4503599627370495.5,
    1e300,
    -1e300,
    Infinity,
    -Infinity,
    Number.NaN,
    68.4 * 1e7,
    (68.4 / 60) * 1e7,
  ];
  const found = round(new Float64Array(values));

  for (const [index, value] of values.entries()) {
    assert.ok(Object.is(found[index], Math.round(value)), `round(${value}) is ${found[index]}`);
  }

  assert.deepEqual(round(new Float32Array([0.5, -0.5, 2.5])), new Float32Array([1, -0, 3]));
});

test("div divides floats and rejects integers", () => {
  assert.deepEqual(div(new Float64Array([1, 7, -3]), 4), new Float64Array([0.25, 1.75, -0.75]));

  const byZero = div(new Float64Array([1, 0]), new Float64Array([0, 0]));

  assert.equal(byZero[0], Infinity);
  assert.ok(Number.isNaN(byZero[1]));
  assert.throws(() => div(new Int32Array([4]), 2), TypeError);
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

test("abs returns the lowest signed integer unchanged and returns 0 for -0", () => {
  assert.deepEqual(abs(new Int16Array([-32_768, -5, 0, 7])), new Int16Array([-32_768, 5, 0, 7]));
  assert.deepEqual(abs(new Uint8Array([0, 200])), new Uint8Array([0, 200]));

  const floats = abs(new Float64Array([-0, -1.5, Number.NaN]));

  assert.ok(Object.is(floats[0], 0));
  assert.equal(floats[1], 1.5);
  assert.ok(Number.isNaN(floats[2]));
});

test("bitwise functions combine the bits of integers and reject floats", () => {
  const a = new Uint16Array([0b1100, 0xffff]);

  assert.deepEqual(bitAnd(a, new Uint16Array([0b1010, 0x00f0])), new Uint16Array([0b1000, 0x00f0]));
  assert.deepEqual(bitOr(a, 0b0001), new Uint16Array([0b1101, 0xffff]));
  assert.deepEqual(bitXor(a, 0xffff), new Uint16Array([0xfff3, 0]));
  assert.deepEqual(bitXor(new Int8Array([1]), -1), new Int8Array([-2]));
  assert.deepEqual(bitAnd(new Int32Array([-1]), 0xffff0000), new Int32Array([-65536]));
  assert.throws(() => bitAnd(new Float32Array(2), 1), TypeError);
});

test("shiftRight copies the sign bit of a signed element, and every other shift sets the vacated bits to zero", () => {
  assert.deepEqual(shiftRight(new Uint8Array([0x81, 0xff]), 1), new Uint8Array([0x40, 0x7f]));
  assert.deepEqual(shiftRight(new Int8Array([-127, 5]), 1), new Int8Array([-64, 2]));
  assert.deepEqual(shiftLeft(new Uint8Array([0x81, 3]), 1), new Uint8Array([0x02, 6]));
  assert.deepEqual(
    shiftLeft(new Uint32Array([1, 1]), new Uint32Array([31, 33])),
    new Uint32Array([0x8000_0000, 2]),
  );
  assert.throws(() => shiftLeft(new Float64Array(2), 1), TypeError);
});

test("mask functions combine the masks that comparisons return", () => {
  const a = new Float64Array([1, 5, NaN, 7, 2, 9, 0, 3, 8]);
  const high = gt(a, 4);
  const odd = new Uint8Array([0b10101010, 0b0]);

  assert.deepEqual(and(high, odd), new Uint8Array([0b00101010, 0b0]));
  assert.deepEqual(or(high, odd), new Uint8Array([0b10101010, 0b1]));
  assert.deepEqual(compact(a, not(high)), new Float64Array([1, NaN, 2, 0, 3]));
  assert.throws(() => and(high, new Uint16Array(2) as never), TypeError);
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
