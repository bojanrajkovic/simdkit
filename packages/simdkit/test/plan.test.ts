import assert from "node:assert/strict";
import { test } from "node:test";

import { input, plan } from "../src/plan.ts";

const decode = plan()
  .loadRuns("i16", { every: "every", at: "at", count: "count" })
  .between("low", "high")
  .as("valid")
  .cast("f64")
  .mulAdd("scale", 1.5)
  .select("valid", NaN)
  .store();

/** Two 8-byte records. Each has three int16 samples that start at byte 2. */
const records = new Uint8Array(new Int16Array([0, 10, -20, 30000, 0, 40, 50, -60]).buffer);
const layout = { every: 8, at: 2, count: 3, low: -100, high: 100, scale: 0.5 };

test("a run without out allocates an array of the exact size", () => {
  assert.deepEqual(
    decode.run(records, layout),
    new Float64Array([6.5, -8.5, NaN, 21.5, 26.5, -28.5]),
  );
});

test("a run with a longer out returns the written part of it", () => {
  const out = new Float64Array(10);
  const written = decode.run(records, layout, out);

  assert.equal(written.length, 6);
  assert.equal(written.buffer, out.buffer);
  assert.equal(out[5], -28.5);
});

test("a run that fills out returns out itself", () => {
  const out = new Float64Array(6);

  assert.equal(decode.run(records, layout, out), out);
});

test("a run throws RangeError when out is too short", () => {
  assert.throws(() => decode.run(records, layout, new Float64Array(5)), RangeError);
});

test("a run throws TypeError when an argument is missing", () => {
  const withoutScale = { every: 8, at: 2, count: 3, low: 0, high: 1 };

  // @ts-expect-error The run needs `scale`.
  assert.throws(() => decode.run(records, withoutScale), TypeError);
});

test("a run throws TypeError for an array backed by a SharedArrayBuffer", () => {
  const shared = new Float64Array(new SharedArrayBuffer(48));

  assert.throws(() => decode.run(records, layout, shared), TypeError);
});

test("a run throws RangeError when out overlaps the input", () => {
  const buffer = new ArrayBuffer(64);
  const bytes = new Uint8Array(buffer, 0, 16);

  assert.throws(() => decode.run(bytes, layout, new Float64Array(buffer, 8, 6)), RangeError);
});

test("a narrowing cast can write over its input", () => {
  const narrow = plan().load("f64").cast("f32").store();
  const data = new Float64Array([1.5, 2.5, 3.5]);
  const out = narrow.run(data, {}, new Float32Array(data.buffer, 0, 3));

  assert.deepEqual(out, new Float32Array([1.5, 2.5, 3.5]));
});

test("a side input supplies one operand for each element", () => {
  const dot = plan().load("f32").mul(input("weights")).sum();
  const result = dot.run(new Float32Array([1, 2, 3]), { weights: new Float32Array([4, 5, 6]) });

  assert.deepEqual(result, new Float32Array([32]));
});

test("reduce returns one array for each reducer, with one value for each window", () => {
  const ranges = plan()
    .load("i32")
    .gt(25)
    .as("big")
    .per("window")
    .reduce({
      low: "min",
      high: "max",
      anyBig: { any: "big" },
      bigSum: { kind: "sum", where: "big" },
    });
  const result = ranges.run(new Int32Array([5, 1, 9, 30, 20, 7, 3]), { window: 3 });

  assert.deepEqual(result, {
    low: new Int32Array([1, 7, 3]),
    high: new Int32Array([9, 30, 3]),
    anyBig: new Uint8Array([0, 1, 0]),
    bigSum: new Int32Array([0, 30, 0]),
  });
});

test("a reducer can have the name of an inherited property", () => {
  const total = plan()
    .load("u8")
    .reduce({ constructor: "sum" as const });

  assert.deepEqual(total.run(new Uint8Array([1, 2, 3]), {}), { constructor: new Uint8Array([6]) });
});

test("a run throws TypeError when a side input isn't a typed array", () => {
  const scaled = plan().load("f32").mul(input("weights")).store();

  // @ts-expect-error `weights` must be a Float32Array.
  assert.throws(() => scaled.run(new Float32Array(2), { weights: 2 }), TypeError);
});

test("a name can't be both a number and a side input", () => {
  assert.throws(() => plan().load("f32").mul("x").add(input("x")), TypeError);
});

test("compact returns only the kept elements", () => {
  const dropNaN = plan()
    .load("f64")
    .isNaN()
    .as("nan")
    .not("nan")
    .as("kept")
    .compact("kept")
    .store();

  assert.deepEqual(dropNaN.run(new Float64Array([1, NaN, 3, NaN]), {}), new Float64Array([1, 3]));
});

test("a stored mask loads back as a side input", () => {
  const data = new Uint16Array([5, 500, 50, 5000]);
  const bits = plan().load("u16").lt(100).as("small").storeMask("small").run(data, {});
  const kept = plan().load("u16").loadMask(input("small")).as("small").select("small", 0).store();

  assert.deepEqual(bits, new Uint8Array([0b0101]));
  assert.equal(
    plan().load("u16").lt(100).as("small").storeMask("small").run(data, {}, new Uint8Array(9))
      .length,
    1,
  );
  assert.deepEqual(kept.run(data, { small: bits }), new Uint16Array([5, 0, 50, 0]));
});

test("storeRuns writes big-endian runs into the caller's records", () => {
  const pack = plan().load("u16").storeRuns({ every: 4, at: 1, count: 1 }, { bigEndian: true });
  const out = new Uint8Array(8).fill(0xee);

  assert.equal(pack.run(new Uint16Array([0x0102, 0x0304]), {}, out), out);
  assert.deepEqual(out, new Uint8Array([0xee, 1, 2, 0xee, 0xee, 3, 4, 0xee]));
  // @ts-expect-error This plan needs `out`.
  assert.throws(() => pack.run(new Uint16Array(2), {}), TypeError);
});

test("byteSwap reverses the bytes of each element", () => {
  const swap = plan().load("u32").byteSwap().store();

  assert.deepEqual(swap.run(new Uint32Array([0x01020304]), {}), new Uint32Array([0x04030201]));
});

test("the builder rejects a mask that no step set", () => {
  // @ts-expect-error No step names a mask "valid".
  assert.throws(() => plan().load("f64").select("valid", 0), TypeError);
});

/**
 * Returns the CRC-16/CCITT-FALSE of `bytes` with `crc` as the initial value. With 0, that is the
 * remainder of `bytes * x^16` divided by 0x11021.
 */
function crc16(bytes: Uint8Array, crc = 0): number {
  for (const byte of bytes) {
    crc ^= byte << 8;

    for (let bit = 0; bit < 8; bit += 1) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }

  return crc;
}

/** Returns `x^power mod 0x11021`. */
function xPower(power: number): bigint {
  let value = 1n;

  for (let i = 0; i < power; i += 1) {
    value <<= 1n;
    value ^= value >> 16n ? 0x11021n : 0n;
  }

  return value;
}

test("crc16 of the bytes that clmulFold wrote matches the CRC of the whole message", () => {
  const fold = plan()
    .load("u8")
    .per("blockBytes")
    .reduce({ folded: { clmulFold: [xPower(192), xPower(128)] } });
  const message = Uint8Array.from({ length: 2 * 4096 + 5 }, (_, index) => (index * 31 + 7) % 256);
  // The fold takes whole 16-byte blocks. `crc16` reads the 5 bytes after them.
  const blocks = message.subarray(0, 2 * 4096);
  const { folded } = fold.run(blocks, { blockBytes: blocks.length });
  // The initial value 0xFFFF is the same as inverting the message's first two bytes.
  const initial = crc16(Uint8Array.from(message, (_, index) => (index < 2 ? 0xff : 0)));

  assert.equal(crc16(new TextEncoder().encode("123456789"), 0xffff), 0x29b1);
  assert.equal(folded.length, 16);
  assert.equal(
    crc16(message.subarray(blocks.length), crc16(folded)) ^ initial,
    crc16(message, 0xffff),
  );
});
