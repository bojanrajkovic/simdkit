# Recipes

simdkit provides general steps and leaves file formats and checksums to the caller. These recipes
build four format-specific jobs from its steps. `packages/simdkit/test/recipes.test.ts` compares
the output of the CRC and row recipes with plain loops.

## Decode scaled samples from fixed-size records

An EDF (European Data Format) file stores each signal as a run of little-endian int16 samples in
every record. Decoding a sample means scaling it to a physical value and replacing an out-of-range sample with NaN.

```ts
import { plan } from "simdkit/plan";

const decode = plan()
  .loadRuns("i16", { every: "recordBytes", at: "offset", count: "samplesPerRecord" })
  .between("digitalMin", "digitalMax")
  .as("valid")
  .cast("f64")
  .sub("digitalMin")
  .mul("scale")
  .add("physicalMin")
  .select("valid", NaN)
  .store();

// `scratch` is as long as the longest signal, and every run writes into it.
const scratch = new Float64Array(maxSamples);

for (const signal of signals) {
  try {
    consume(decode.run(records, signal, scratch));
  } catch (error) {
    // `run` throws a RangeError when the layout doesn't fit in a record.
    console.error(signal, error);
  }
}
```

One plan decodes every signal, because each run takes the layout and the scale as arguments. `run`
returns the part of `scratch` that it wrote. Copy that part if you need it after the next run.

The plan runs the `between`, the `cast`, the arithmetic, and the `select` as one loop that stores
each sample once.

## Find the lowest and highest sample of each bucket

A waveform view draws one vertical line per pixel, from the lowest sample in that pixel's time
range to the highest. `per` splits the stream into buckets, and each reducer writes one value per
bucket.

```ts
const extents = plan()
  .loadRuns("i16", { every: "recordBytes", at: "offset", count: "samplesPerRecord" })
  .between("digitalMin", "digitalMax")
  .as("valid")
  .per("samplesPerBucket")
  .reduce({
    low: { kind: "min", where: "valid" },
    high: { kind: "max", where: "valid" },
  });

const { low, high } = extents.run(records, { ...signal, samplesPerBucket: 250 });
```

The plan reduces the stored int16 values, so the caller scales two values per bucket and not
every sample. For a bucket with no valid sample, the plan writes the largest int16 to `low` and
the smallest to `high`.

## Smooth a signal with a moving average

A centered moving average replaces each sample with the mean of the samples around it. The plan
loads the first sample of each window and adds the window's other four samples to it. The plan
reads those four from side inputs. Each side input is a view of the same array that starts one
sample later than the last.

```ts
const average5 = plan()
  .load("f64")
  .add(input("second"))
  .add(input("third"))
  .add(input("fourth"))
  .add(input("fifth"))
  .div(5)
  .store();

const smoothed = new Float64Array(samples.length);
const windows = samples.length - 4;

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
```

The plan writes every sample that has a full window. The first two and the last two samples of
`smoothed` have a shorter window, so the caller computes those in a plain loop. The output must
not overlap `samples`: `run` throws a `RangeError` when an output overlaps a side input.

## Compute a CRC

A CRC is the remainder left when the message, read as a polynomial over GF(2), is divided by a
generator polynomial `P`. `clmulFold` shortens a message to 16 bytes that leave the same
remainder. A bit-at-a-time CRC then runs over those 16 bytes and the bytes after the last whole
16-byte block.

This recipe computes CRC-16/CCITT-FALSE: `P` is `x^16 + x^12 + x^5 + 1` and the initial value is
0xFFFF.

```ts
import { clmulFold } from "simdkit/gf2";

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

/** Returns x^power mod P. */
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
```

`initial` depends only on the message's length. When every message has the same length, compute
it once. For a different CRC, change the polynomial in `crcBits` and `xPower`. `clmulFold` reads
the highest power of `x` from the top bit of the first byte, so the recipe works for non-reflected
CRCs only.

To check every fixed-size record of a buffer in one call, use the `clmulFold` reducer in a plan. This plan
writes 16 bytes for each record:

```ts
const fold = plan()
  .loadRuns("u8", { every: "recordBytes", at: 0, count: "folded" })
  .per("folded")
  .reduce({ state: { clmulFold: K } });
```

## Encode rows with nullable fields

A row in Postgres binary `COPY` format, called a tuple, is a 16-bit field count and then, for each
field, a 32-bit length and the value, all big-endian. A null field has the length -1 and no value, so a row with a null
is shorter than the others.

The recipe writes every row at its full size, column by column, and then removes the values of
the null fields in one pass:

```mermaid
flowchart LR
  T[fillPattern: the bytes every row shares] --> V[storeRuns: each column's values]
  V --> L[storeRuns: -1 as the length of each null]
  L --> K[storeRuns: clear the keep bytes of each null's value]
  K --> C[compact: drop the 16-bit lanes whose keep byte is clear]
```

```ts
import { fillPattern } from "simdkit/move";
import { input, plan } from "simdkit/plan";

// A row has two nullable float64 fields. Each field is a 4-byte length and an 8-byte value.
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
  const out = fillPattern(new Uint8Array(columns[0].length * ROW_BYTES), new Uint8Array(template.buffer));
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
```

The compaction works on 16-bit lanes because every field boundary falls on an even byte. Use
8-bit lanes for a row layout with odd offsets.

The last three steps only change rows that have a null. To skip those steps, test each column
for NaN first:

```ts
const anyNaN = plan().load("f64").isNaN().as("nan").reduce({ found: { any: "nan" } });
```

The plans write one column at a time across the whole output. Encode a few thousand rows per call
so the output stays in the CPU's cache.
