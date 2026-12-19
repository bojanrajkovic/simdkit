// Checks the moving-average, CRC, row, pixel, and PNG filter recipes from docs/recipes.md against
// plain loops.
import assert from "node:assert/strict";
import { test } from "node:test";

import { shuffle } from "../src/convert.ts";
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

test("the channel-order recipe swaps red and blue in place", () => {
  const random = sequence(5);
  const bgra = Uint8Array.from({ length: 4 * 1500 }, () => Math.floor(random() * 256));
  const expected = new Uint8Array(bgra.length);

  for (let at = 0; at < bgra.length; at += 4) {
    expected.set([bgra[at + 2]!, bgra[at + 1]!, bgra[at]!, bgra[at + 3]!], at);
  }

  assert.equal(shuffle(bgra, [2, 1, 0, 3], bgra), bgra);
  assert.deepEqual(bgra, expected);
});

test("the greyscale recipe matches integer arithmetic on each pixel", () => {
  const channel = { every: 4, count: 1 } as const;
  const red = plan()
    .loadRuns("u8", { ...channel, at: 0 })
    .cast("u16")
    .mul(77)
    .store();
  const green = plan()
    .loadRuns("u8", { ...channel, at: 1 })
    .cast("u16")
    .mulAdd(150, input("sum"))
    .store();
  const blue = plan()
    .loadRuns("u8", { ...channel, at: 2 })
    .cast("u16")
    .mulAdd(29, input("sum"))
    .shiftRight(8)
    .cast("u8")
    .store();
  const random = sequence(9);

  for (const pixels of [0, 1, 255, 3000]) {
    const rgba = Uint8Array.from({ length: 4 * pixels }, () => Math.floor(random() * 256));

    // Makes the first pixel white. The three weights add up to 256, so white must convert to 255.
    rgba.fill(255, 0, Math.min(4, rgba.length));

    const partial = red.run(rgba, {});
    const sum = green.run(rgba, { sum: partial });
    const grey = blue.run(rgba, { sum });

    for (let pixel = 0; pixel < pixels; pixel += 1) {
      const at = 4 * pixel;
      const expected = (77 * rgba[at]! + 150 * rgba[at + 1]! + 29 * rgba[at + 2]!) >> 8;

      assert.equal(grey[pixel], expected, `pixel ${pixel} of ${pixels}`);
    }
  }
});

// The PNG recipe filters one row of pixels. A filter predicts each byte from the byte one pixel
// to its left and the byte above it, and stores the byte minus the prediction, modulo 256.

/** Filters `row` with a plain loop. Returns one array for each PNG filter type, 0 to 3. */
function filterWithLoops(row: Uint8Array, above: Uint8Array, pixelBytes: number): Uint8Array[] {
  const filtered = [0, 1, 2, 3].map(() => new Uint8Array(row.length));

  for (let i = 0; i < row.length; i += 1) {
    const left = row[i - pixelBytes] ?? 0;
    const up = above[i] ?? 0;

    filtered[0]![i] = row[i]!;
    filtered[1]![i] = row[i]! - left;
    filtered[2]![i] = row[i]! - up;
    filtered[3]![i] = row[i]! - ((left + up) >> 1);
  }

  return filtered;
}

/** Reads each byte of `filtered` as a signed value and returns the sum of the absolute values. */
function costWithLoop(filtered: Uint8Array): number {
  let cost = 0;

  for (const byte of filtered) {
    cost += byte < 128 ? byte : 256 - byte;
  }

  return cost;
}

test("the PNG filter recipe matches plain loops and picks the cheapest filter", () => {
  const difference = plan().load("u8").sub(input("predicted")).store();
  const shared = plan().load("u8").bitAnd(input("above")).store();
  const mean = plan().load("u8").bitXor(input("above")).shiftRight(1).add(input("shared")).store();
  const cost = plan().load("i8").cast("i32").abs().reduce({ total: "sum" });
  const random = sequence(21);

  for (const [pixelBytes, pixels] of [
    [1, 1],
    [3, 5],
    [4, 700],
    [8, 1300],
  ] as const) {
    const rowBytes = pixelBytes * pixels;
    // Each buffer starts with one pixel of zeros, so the first pixel has a left neighbor.
    const current = new Uint8Array(pixelBytes + rowBytes);
    const prior = new Uint8Array(pixelBytes + rowBytes);
    const row = current.subarray(pixelBytes);
    const left = current.subarray(0, rowBytes);
    const above = prior.subarray(pixelBytes);
    // Fills `target` with a slow gradient and some noise, so that the filters have different costs.
    const fill = (target: Uint8Array, step: number): void => {
      for (let i = 0; i < target.length; i += 1) {
        target[i] = Math.floor(i / pixelBytes) * step + (random() < 0.2 ? random() * 256 : 0);
      }
    };

    fill(row, 3);
    fill(above, 2);

    const scratch = new Uint8Array(rowBytes);
    const predicted = new Uint8Array(rowBytes);
    const candidates = [0, 1, 2, 3].map(() => new Uint8Array(rowBytes));

    candidates[0]!.set(row);
    difference.run(row, { predicted: left }, candidates[1]);
    difference.run(row, { predicted: above }, candidates[2]);
    shared.run(left, { above }, scratch);
    mean.run(left, { above, shared: scratch }, predicted);
    difference.run(row, { predicted }, candidates[3]);

    const expected = filterWithLoops(row, above, pixelBytes);
    const costs = candidates.map((candidate, type) => {
      assert.deepEqual(candidate, expected[type], `filter ${type}, ${pixelBytes} bytes per pixel`);

      const signed = new Int8Array(candidate.buffer, candidate.byteOffset, candidate.length);

      return cost.run(signed, {}).total[0]!;
    });

    assert.deepEqual(costs, expected.map(costWithLoop));
  }
});
