// Checks the moving-average, CRC, and row recipes from docs/recipes.md against plain loops.
import assert from "node:assert/strict";
import { test } from "node:test";

import { clmulFold } from "../src/gf2.ts";
import { fillPattern } from "../src/move.ts";
import { input, plan } from "../src/plan.ts";

/** Returns a function that generates the same pseudo-random numbers in [0, 1) for a given `seed`. */
function sequence(seed: number): () => number {
  return () => {
    seed = (Math.imul(seed, 1_664_525) + 1_013_904_223) >>> 0;

    return seed / 2 ** 32;
  };
}

test("the moving-average recipe matches a plain loop bit for bit", () => {
  const average5 = plan()
    .load("f64")
    .add(input("second"))
    .add(input("third"))
    .add(input("fourth"))
    .add(input("fifth"))
    .div(5)
    .store();
  const random = sequence(11);

  // With 4 samples, `windows` is 0 and the plan doesn't run. The 3000-sample array spans three
  // chunks.
  for (const length of [0, 4, 5, 6, 1023, 3000]) {
    const samples = Float64Array.from({ length }, (_, index) =>
      index % 97 === 13 ? Number.NaN : Math.round(random() * 60_000) - 30_000,
    );
    const smoothed = new Float64Array(length);
    const windows = length - 4;

    if (windows > 0) {
      average5.run(
        samples.subarray(0, windows),
        {
          second: samples.subarray(1),
          third: samples.subarray(2),
          fourth: samples.subarray(3),
          fifth: samples.subarray(4),
        },
        smoothed.subarray(2, 2 + windows),
      );
    }

    for (let i = 2; i < length - 2; i += 1) {
      const sum =
        (samples[i - 2] ?? 0) +
        (samples[i - 1] ?? 0) +
        (samples[i] ?? 0) +
        (samples[i + 1] ?? 0) +
        (samples[i + 2] ?? 0);

      assert.ok(Object.is(smoothed[i], sum / 5), `sample ${i} of ${length}`);
    }
  }
});

// The CRC recipe computes CRC-16/CCITT-FALSE. Its generator polynomial is x^16 + x^12 + x^5 + 1
// and its initial value is 0xFFFF.

/** Continues `crc` over `bytes`, one bit at a time. */
function crcBits(bytes: Uint8Array, crc: number): number {
  for (const byte of bytes) {
    crc ^= byte << 8;

    for (let bit = 0; bit < 8; bit += 1) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }

  return crc;
}

/** Returns x^power mod the generator polynomial. */
function xPower(power: number): bigint {
  let value = 1n;

  for (let i = 0; i < power; i += 1) {
    value <<= 1n;
    value ^= value >> 16n ? 0x11021n : 0n;
  }

  return value;
}

const K = [xPower(192), xPower(128)] as const;
const state = new Uint8Array(16);

function crc16(bytes: Uint8Array): number {
  const folded = bytes.length - (bytes.length % 16);
  // `clmulFold` starts from zero. To apply the initial value 0xFFFF, XOR the result with the CRC,
  // started from 0, of a message of the same length that holds 0xFF, 0xFF, and then zeros.
  const initial = crcBits(new Uint8Array(bytes.length).fill(0xff, 0, 2), 0);
  let crc = 0;

  if (folded > 0) {
    crc = crcBits(clmulFold(bytes.subarray(0, folded), K, state), 0);
  }

  return crcBits(bytes.subarray(folded), crc) ^ initial;
}

test("the CRC-16 recipe matches the check value of CRC-16/CCITT-FALSE", () => {
  assert.equal(crc16(new TextEncoder().encode("123456789")), 0x29b1);
});

test("the CRC-16 recipe matches a bit-at-a-time CRC for every length up to 100 bytes", () => {
  const random = sequence(7);

  for (let length = 2; length <= 100; length += 1) {
    const bytes = Uint8Array.from({ length }, () => Math.floor(random() * 256));

    assert.equal(crc16(bytes), crcBits(bytes, 0xffff), `length ${length}`);
  }
});

// The COPY recipe encodes rows of two nullable float64 fields in the tuple format of Postgres
// binary COPY. A tuple is a 16-bit field count and then, for each field, a 32-bit length and the
// value. A null field has the length -1 and no value.

const FIELD_BYTES = 12;
const ROW_BYTES = 2 + 2 * FIELD_BYTES;
const BIG_ENDIAN = { bigEndian: true };

const template = new DataView(new ArrayBuffer(ROW_BYTES));

template.setInt16(0, 2);
template.setInt32(2, 8);
template.setInt32(2 + FIELD_BYTES, 8);

// Each plan writes one field of every row. `at` is the field's offset in the row.
const values = plan().load("f64").storeRuns({ every: ROW_BYTES, at: "at", count: 1 }, BIG_ENDIAN);
const present = plan().load("f64").isNaN().as("nan").not("nan").as("present");
const lengths = present
  .cast("i32")
  .mul(0)
  .add(8)
  .select("present", -1)
  .storeRuns({ every: ROW_BYTES, at: "at", count: 1 }, BIG_ENDIAN);
// A row is thirteen 16-bit lanes, and `keep` has one byte per lane. This plan clears the four
// `keep` bytes of a null field's value.
const drops = present
  .cast("u32")
  .mul(0)
  .add(0x01010101)
  .select("present", 0)
  .storeRuns({ every: ROW_BYTES / 2, at: "at", count: 1 });
const bits = plan().load("u8").gt(0).as("keep").storeMask("keep");
const compact = plan().load("u16").loadMask(input("keep")).as("keep").compact("keep").store();

function copyRows(columns: readonly [Float64Array, Float64Array]): Uint8Array {
  const out = fillPattern(
    new Uint8Array(columns[0].length * ROW_BYTES),
    new Uint8Array(template.buffer),
  );
  const keep = new Uint8Array(out.length / 2).fill(1);

  for (const [index, column] of columns.entries()) {
    const at = 2 + index * FIELD_BYTES;

    values.run(column, { at: at + 4 }, out);
    lengths.run(column, { at }, out);
    drops.run(column, { at: (at + 4) / 2 }, keep);
  }

  const lanes = new Uint16Array(out.buffer);
  const kept = compact.run(lanes, { keep: bits.run(keep, {}) }, lanes);

  return new Uint8Array(kept.buffer, kept.byteOffset, kept.byteLength);
}

function copyRowsWithDataView(columns: readonly [Float64Array, Float64Array]): Uint8Array {
  const view = new DataView(new ArrayBuffer(columns[0].length * ROW_BYTES));
  let at = 0;

  for (let row = 0; row < columns[0].length; row += 1) {
    view.setInt16(at, 2);
    at += 2;

    for (const column of columns) {
      const value = column[row] ?? NaN;

      view.setInt32(at, Number.isNaN(value) ? -1 : 8);
      at += 4;

      if (!Number.isNaN(value)) {
        view.setFloat64(at, value);
        at += 8;
      }
    }
  }

  return new Uint8Array(view.buffer, 0, at);
}

test("the COPY rows recipe matches a DataView encoder, with and without nulls", () => {
  for (const nulls of [0, 0.3, 1]) {
    const random = sequence(11);
    const column = (): Float64Array =>
      Float64Array.from({ length: 2500 }, () => (random() < nulls ? NaN : random() * 100 - 50));
    const columns = [column(), column()] as const;

    assert.deepEqual(copyRows(columns), copyRowsWithDataView(columns), `${nulls * 100}% null`);
  }
});
