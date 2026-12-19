/** Helpers for the functions that run one step over an array. Each function builds a one-step plan and runs it. */

import { type Arrays, type DType, input, plan, type Stream } from "./plan.ts";

export type TypedArray = Arrays[DType];

const DTYPES: Record<string, DType> = {
  Uint8Array: "u8",
  Int8Array: "i8",
  Uint16Array: "u16",
  Int16Array: "i16",
  Uint32Array: "u32",
  Int32Array: "i32",
  BigUint64Array: "u64",
  BigInt64Array: "i64",
  Float32Array: "f32",
  Float64Array: "f64",
};

/** Returns the element type of a typed array. A subclass such as `Buffer` has its parent's type. */
export function dtypeOf(array: TypedArray): DType {
  const dtype =
    DTYPES[(array as { [Symbol.toStringTag]?: string } | null)?.[Symbol.toStringTag] ?? ""];

  if (dtype === undefined) {
    throw new TypeError("expected a typed array with a supported element type");
  }

  return dtype;
}

/**
 * Starts a plan that loads `dtype`. The return type is widened so that one call site can build a
 * plan for any element type.
 */
export function stream(dtype: DType): Stream<DType, string, unknown, string, TypedArray> {
  return plan().load(dtype) as never;
}

interface Runnable {
  run(input: TypedArray, args: object, out?: unknown): unknown;
}

const plans = new Map<string, Runnable>();

/** Returns the plan stored under `key`, and builds it on first use. */
export function cached(key: string, build: () => unknown): Runnable {
  let found = plans.get(key);

  if (found === undefined) {
    found = build() as Runnable;
    plans.set(key, found);
  }

  return found;
}

/**
 * Returns the plan operand for `value`. A number becomes the argument `name`, and an array becomes
 * the side input `name`.
 */
export function operand(name: string, value: unknown) {
  if (typeof value === "number") {
    return name;
  }

  if (!ArrayBuffer.isView(value)) {
    throw new TypeError(`\`${name}\` must be a number or a typed array`);
  }

  return input(name);
}
