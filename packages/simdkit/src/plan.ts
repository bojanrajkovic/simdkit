/**
 * Builds plans. A plan reads elements from a typed array, runs a chain of steps over them in
 * native code, and writes the results. Build a plan once and run it many times.
 *
 * ```ts
 * const decode = plan()
 *   .loadRuns("i16", { every: "recordBytes", at: "offset", count: "samples" })
 *   .between("digitalMin", "digitalMax").as("valid")
 *   .cast("f64")
 *   .mulAdd("scale", "offset0")
 *   .select("valid", NaN)
 *   .store();
 *
 * const samples = decode.run(bytes, { recordBytes: 6002, offset: 2, samples: 1500, ... });
 * ```
 */

import { Plan as NativePlan } from "../native.js";

/** Maps each element type to the typed array that holds it. */
export interface Arrays {
  u8: Uint8Array;
  i8: Int8Array;
  u16: Uint16Array;
  i16: Int16Array;
  u32: Uint32Array;
  i32: Int32Array;
  u64: BigUint64Array;
  i64: BigInt64Array;
  f32: Float32Array;
  f64: Float64Array;
}

export type DType = keyof Arrays;

const ARRAYS: {
  [D in DType]: {
    new (length: number): Arrays[D];
    readonly BYTES_PER_ELEMENT: number;
    readonly name: string;
  };
} = {
  u8: Uint8Array,
  i8: Int8Array,
  u16: Uint16Array,
  i16: Int16Array,
  u32: Uint32Array,
  i32: Int32Array,
  u64: BigUint64Array,
  i64: BigInt64Array,
  f32: Float32Array,
  f64: Float64Array,
};

declare const sideInput: unique symbol;

/** Names an array passed to each run, with one element for each element of the stream. */
export interface SideInput<N extends string> {
  readonly [sideInput]: true;
  readonly name: N;
}

/** Names a side-input array as a step's operand: `plan().load("f32").mul(input("weights"))`. */
export function input<N extends string>(name: N): SideInput<N> {
  return { name } as SideInput<N>;
}

/**
 * A step's operand: a number fixed in the plan, the name of a number passed to each run, or a
 * side-input array.
 */
export type Operand = number | string | SideInput<string>;

/** A number fixed in the plan, or the name of a number passed to each run. */
export type Scalar = number | string;

type ArgOf<V> = V extends string ? V : never;
type InputOf<V, D> = V extends SideInput<infer N> ? { [K in N]: D } : unknown;

/** Locates runs of elements in fixed-size records. */
export interface Runs {
  /** The size of a record in bytes. */
  every: Scalar;
  /** The byte offset of the run within each record. */
  at: Scalar;
  /** The number of elements in each run. */
  count: Scalar;
}

export interface ByteOrder {
  /** Reads or writes each element with its most significant byte first. */
  bigEndian?: boolean;
}

/** The arguments of a run: a number for each named argument, an array for each side input. */
export type RunArgs<A extends string, I> = object & { [K in A]: number } & {
  [K in keyof I]: I[K] extends DType ? Arrays[I[K]] : never;
};

/** A plan that is ready to run. */
export interface Plan<In, Args, Out, OutParam = Out> {
  /**
   * Runs the plan over `input` and returns what it wrote. Without `out`, the run allocates the
   * result. With `out`, the run writes to `out` and returns the part it wrote, which is `out`
   * itself when the run fills it. `out` can be longer than the run needs.
   *
   * Throws a `RangeError` when an array is too short or an output overlaps another array. Throws
   * a `TypeError` when an array is backed by a `SharedArrayBuffer`, or when an argument has the
   * wrong type.
   */
  run(input: In, args: Args, out?: OutParam): Out;
}

/** A plan that writes into records that the caller supplies. */
export interface RecordsPlan<In, Args> {
  /**
   * Runs the plan over `input`, writes into the records of `out`, and returns `out`. It throws
   * as {@link Plan.run} does.
   */
  run(input: In, args: Args, out: Uint8Array): Uint8Array;
}

/**
 * A reducer of a `reduce` sink. `where` is the name of a mask, and the reducer reads only the
 * elements where the mask is set. `any` writes 1 for a window where the mask is set for any
 * element, and 0 otherwise.
 *
 * `clmulFold` does the slow part of a CRC. It reads each window of a `u8` stream as a polynomial
 * over GF(2), with the highest powers of `x` in the first byte, and writes 16 bytes that leave the
 * same remainder when divided by a generator polynomial `P`. Its two constants are
 * `[x^192 mod P, x^128 mod P]`. Each window's length must be a multiple of 16.
 */
export type Reducer<M extends string> =
  | "sum"
  | "min"
  | "max"
  | { kind: "sum" | "min" | "max"; where: M }
  | { any: M }
  | { clmulFold: readonly [bigint, bigint] };

type ReducedArray<R, D extends DType> = R extends { any: string } | { clmulFold: unknown }
  ? Uint8Array
  : Arrays[D];

type Json = Record<string, unknown>;

interface State {
  source: Json;
  dtype: DType;
  steps: readonly Json[];
  /** The name or fixed value of each argument, by index. */
  args: readonly Scalar[];
  inputs: readonly { name: string; dtype: DType }[];
  masks: readonly string[];
  per?: number;
}

/** Collects the changes that one builder method makes to the state. */
class Draft {
  args: Scalar[];
  inputs: { name: string; dtype: DType }[];
  masks: string[];
  readonly state: State;

  constructor(state: State) {
    this.state = state;
    this.args = [...state.args];
    this.inputs = [...state.inputs];
    this.masks = [...state.masks];
  }

  scalar(value: Scalar): number {
    // Every use of a named argument shares one slot. Each fixed value is stored in a new slot.
    const found = typeof value === "string" ? this.args.indexOf(value) : -1;

    if (this.inputs.some((input) => input.name === value)) {
      throw new TypeError(`"${value}" is used as a number and as a side input`);
    }

    return found >= 0 ? found : this.args.push(value) - 1;
  }

  input(name: string, dtype: DType): number {
    const found = this.inputs.findIndex((input) => input.name === name);

    if (this.args.includes(name)) {
      throw new TypeError(`"${name}" is used as a number and as a side input`);
    }

    if (found < 0) {
      return this.inputs.push({ name, dtype }) - 1;
    }

    if (this.inputs[found]!.dtype !== dtype) {
      throw new TypeError(
        `side input "${name}" is used as ${dtype} and as ${this.inputs[found]!.dtype}`,
      );
    }

    return found;
  }

  operand(value: Operand): Json {
    return typeof value === "object"
      ? { input: this.input(value.name, this.state.dtype) }
      : { arg: this.scalar(value) };
  }

  runs(runs: Runs): Json {
    return {
      every: this.scalar(runs.every),
      at: this.scalar(runs.at),
      count: this.scalar(runs.count),
    };
  }

  mask(name: string): number {
    const found = this.masks.indexOf(name);

    if (found < 0) {
      throw new TypeError(`no earlier step sets mask "${name}"`);
    }

    return found;
  }

  newMask(name: string): number {
    if (this.masks.includes(name)) {
      throw new TypeError(`mask "${name}" is already set`);
    }

    return this.masks.push(name) - 1;
  }

  /** Returns the state with the arguments, side inputs, and masks that this draft added. */
  done(): State {
    return { ...this.state, args: this.args, inputs: this.inputs, masks: this.masks };
  }

  step(step: Json, dtype: DType = this.state.dtype): State {
    return { ...this.done(), dtype, steps: [...this.state.steps, step] };
  }
}

/** A step that computes a mask. Call `as` to name the mask and return to the stream. */
export class MaskStep<D extends DType, A extends string, I, M extends string, In> {
  readonly #finish: (name: string) => State;

  /** @internal */
  constructor(finish: (name: string) => State) {
    this.#finish = finish;
  }

  /** Names the mask, so that later steps can use it. */
  as<N extends string>(name: N): Stream<D, A, I, M | N, In> {
    return new Stream(this.#finish(name));
  }
}

/** An output array. Each window writes `width` elements to it. `width` defaults to 1. */
type Out = { name: string; dtype: DType; width?: number };

/**
 * What `run` takes as `out` and returns: one array of elements, the caller's records, one array
 * of packed mask bits, or an object of arrays keyed by name.
 */
type Mode = "array" | "records" | "bits" | "arrays";

class Runner {
  readonly #native: NativePlan;
  readonly #block: Float64Array;
  readonly #slots: readonly (readonly [string, number])[];
  readonly #inputs: State["inputs"];
  readonly #outs: readonly Out[];
  readonly #mode: Mode;

  constructor(state: State, sink: Json, outs: readonly Out[], mode: Mode) {
    const spec = {
      source: state.source,
      steps: state.steps,
      sink,
      args: state.args.length,
      inputs: state.inputs.map((input) => input.dtype),
      masks: state.masks.length,
    };

    this.#native = new NativePlan(JSON.stringify(spec));
    this.#block = Float64Array.from(state.args, (arg) => (typeof arg === "number" ? arg : 0));
    this.#slots = state.args.flatMap((arg, index) =>
      typeof arg === "string" ? [[arg, index] as const] : [],
    );
    this.#inputs = state.inputs;
    this.#outs = outs;
    this.#mode = mode;
  }

  run(input: TypedArray, args: Record<string, unknown>, out?: unknown): unknown {
    const block = this.#block;

    for (const [name, index] of this.#slots) {
      const value = args[name];

      if (typeof value !== "number") {
        throw new TypeError(`argument "${name}" must be a number`);
      }

      block[index] = value;
    }

    const inputs = this.#inputs.map(({ name, dtype }) =>
      typed(args[name], dtype, `side input "${name}"`),
    );
    const mode = this.#mode;
    const given = (mode === "arrays" ? (out ?? {}) : { out }) as Record<
      string,
      TypedArray | undefined
    >;
    let sizes: number[] | undefined;
    const outputs = this.#outs.map(({ name, dtype }, index) => {
      // A reducer can have the name of an inherited property, such as "constructor".
      const array = Object.hasOwn(given, name) ? given[name] : undefined;

      if (array !== undefined) {
        return typed(array, dtype, mode === "arrays" ? `output "${name}"` : "`out`");
      }

      if (mode === "records") {
        throw new TypeError("this plan writes into records, so the run needs `out`");
      }

      sizes ??= this.#native.shape(input.byteLength, block);

      const Typed = ARRAYS[dtype];

      return new Typed(sizes[index + 1]! / Typed.BYTES_PER_ELEMENT);
    });

    const written = this.#native.run(input, block, inputs, outputs);

    switch (mode) {
      case "records":
        return outputs[0];
      case "bits":
        return trim(outputs[0]!, Math.ceil(written / 8));
      case "array":
        return trim(outputs[0]!, written);
      case "arrays":
        break;
    }

    return Object.fromEntries(
      this.#outs.map(({ name, width = 1 }, index) => [
        name,
        trim(outputs[index]!, written * width),
      ]),
    );
  }
}

type TypedArray = Arrays[DType];

/**
 * Builds the native plan and casts the runner to `P`, because the builder's types describe `run`
 * more precisely than `Runner` does.
 */
function compile<P>(...parts: ConstructorParameters<typeof Runner>): P {
  return new Runner(...parts) as unknown as P;
}

/**
 * Returns `value` when it's an instance of the typed array class for `dtype`, and throws a
 * `TypeError` otherwise. Native code reads the array's bytes as `dtype`.
 */
function typed(value: unknown, dtype: DType, what: string): TypedArray {
  if (!(value instanceof ARRAYS[dtype])) {
    throw new TypeError(`${what} must be an instance of ${ARRAYS[dtype].name}`);
  }

  return value;
}

function trim(array: TypedArray, length: number): TypedArray {
  return length === array.length ? array : array.subarray(0, length);
}

/** A source and the steps after it. Streams are immutable, so each method returns a new stream. */
export class Stream<D extends DType, A extends string, I, M extends string, In = unknown> {
  readonly #state: State;

  /** @internal */
  constructor(state: State) {
    this.#state = state;
  }

  #step<D2 extends DType, A2 extends string, I2, M2 extends string>(
    build: (draft: Draft) => State,
  ): Stream<D2, A2, I2, M2, In> {
    return new Stream(build(new Draft(this.#state)));
  }

  #arith<V extends Operand>(kind: string, value: V) {
    return this.#step<D, A | ArgOf<V>, I & InputOf<V, D>, M>((draft) =>
      draft.step({ op: "arith", kind, value: draft.operand(value) }),
    );
  }

  #maskStep<A2 extends string, I2>(build: (draft: Draft, mask: number) => Json) {
    return new MaskStep<D, A2, I2, M, In>((name) => {
      const draft = new Draft(this.#state);
      const mask = draft.newMask(name);

      return draft.step(build(draft, mask));
    });
  }

  /** Adds `value` to each element. Integers wrap. */
  add<V extends Operand>(value: V) {
    return this.#arith("add", value);
  }

  /** Subtracts `value` from each element. Integers wrap. */
  sub<V extends Operand>(value: V) {
    return this.#arith("sub", value);
  }

  /** Multiplies each element by `value`. Integers wrap. */
  mul<V extends Operand>(value: V) {
    return this.#arith("mul", value);
  }

  /** Divides each element by `value`. The elements must be floats. */
  div<V extends Operand>(value: V) {
    return this.#arith("div", value);
  }

  /**
   * Rounds each element to the nearest integer, or toward positive infinity for a tie, as
   * `Math.round` does. Integer elements stay unchanged.
   */
  round() {
    return this.#step<D, A, I, M>((draft) => draft.step({ op: "round" }));
  }

  /**
   * Replaces each element with its absolute value. The step returns the lowest value of a signed
   * integer type unchanged, because its negation overflows.
   */
  abs() {
    return this.#step<D, A, I, M>((draft) => draft.step({ op: "abs" }));
  }

  /** Replaces each element with `value` where `value` is smaller. */
  minimum<V extends Operand>(value: V) {
    return this.#arith("minimum", value);
  }

  /** Replaces each element with `value` where `value` is larger. */
  maximum<V extends Operand>(value: V) {
    return this.#arith("maximum", value);
  }

  /**
   * Replaces each element with the bitwise AND of the element and `value`. The elements must be
   * integers. The step reads a number as a bit pattern, so -1 sets every bit.
   */
  bitAnd<V extends Operand>(value: V) {
    return this.#arith("and", value);
  }

  /**
   * Replaces each element with the bitwise OR of the element and `value`. The elements must be
   * integers. The step reads a number as a bit pattern, so -1 sets every bit.
   */
  bitOr<V extends Operand>(value: V) {
    return this.#arith("or", value);
  }

  /**
   * Replaces each element with the bitwise XOR of the element and `value`. The elements must be
   * integers. The step reads a number as a bit pattern, so -1 sets every bit.
   */
  bitXor<V extends Operand>(value: V) {
    return this.#arith("xor", value);
  }

  /**
   * Shifts each element's bits left by `value` and sets the vacated low bits to zero. The
   * elements must be integers. The step uses `value` modulo the element's width in bits, so
   * shifting an 8-bit element by 9 shifts it by 1.
   */
  shiftLeft<V extends Operand>(value: V) {
    return this.#arith("shiftleft", value);
  }

  /**
   * Shifts each element's bits right by `value` modulo the element's width in bits. The elements
   * must be integers. For a signed element, the step copies the sign bit into the vacated high
   * bits, as `>>` does. For an unsigned element, it sets them to zero, as `>>>` does.
   */
  shiftRight<V extends Operand>(value: V) {
    return this.#arith("shiftright", value);
  }

  /** Replaces each element `x` with `x * a + b`. */
  mulAdd<V extends Operand, W extends Operand>(a: V, b: W) {
    return this.#step<D, A | ArgOf<V> | ArgOf<W>, I & InputOf<V, D> & InputOf<W, D>, M>((draft) =>
      draft.step({ op: "mulAdd", a: draft.operand(a), b: draft.operand(b) }),
    );
  }

  /**
   * Converts each element to the element type `to`. The result matches what a typed array stores
   * for the same number, except that a float outside an integer type's range becomes the nearest
   * value in range. NaN becomes 0, as it does in a typed array.
   */
  cast<D2 extends DType>(to: D2) {
    return this.#step<D2, A, I, M>((draft) => draft.step({ op: "cast", to }, to));
  }

  /**
   * Rearranges the bytes within each group of `order.length` bytes: byte `i` of the result is
   * byte `order[i]` of the group. `order.length` must be a power of two from 1 to 16 and a
   * multiple of the element size.
   */
  shuffle(order: readonly number[]) {
    return this.#step<D, A, I, M>((draft) => draft.step({ op: "shuffle", order: [...order] }));
  }

  /** Reverses the bytes of each element. */
  byteSwap() {
    const size = ARRAYS[this.#state.dtype].BYTES_PER_ELEMENT;

    return this.shuffle(Array.from({ length: size }, (_, index) => size - 1 - index));
  }

  /** Computes a mask that is set where the element is less than `value`. */
  lt<V extends Operand>(value: V) {
    return this.#compare("lt", value);
  }

  /** Computes a mask that is set where the element is greater than `value`. */
  gt<V extends Operand>(value: V) {
    return this.#compare("gt", value);
  }

  /** Computes a mask that is set where the element equals `value`. */
  eq<V extends Operand>(value: V) {
    return this.#compare("eq", value);
  }

  #compare<V extends Operand>(kind: string, value: V) {
    return this.#maskStep<A | ArgOf<V>, I & InputOf<V, D>>((draft, mask) => ({
      op: "compare",
      kind,
      value: draft.operand(value),
      mask,
    }));
  }

  /** Computes a mask that is set where `low <= element <= high`. */
  between<V extends Operand, W extends Operand>(low: V, high: W) {
    return this.#maskStep<A | ArgOf<V> | ArgOf<W>, I & InputOf<V, D> & InputOf<W, D>>(
      (draft, mask) => ({
        op: "between",
        low: draft.operand(low),
        high: draft.operand(high),
        mask,
      }),
    );
  }

  /** Computes a mask that is set where the element is NaN. */
  isNaN() {
    return this.#maskStep<A, I>((_, mask) => ({ op: "isNan", mask }));
  }

  /** Computes a mask that is set where both `a` and `b` are set. */
  and(a: M, b: M) {
    return this.#maskStep<A, I>((draft, mask) => ({
      op: "maskAnd",
      a: draft.mask(a),
      b: draft.mask(b),
      mask,
    }));
  }

  /** Computes a mask that is set where `a` or `b` is set. */
  or(a: M, b: M) {
    return this.#maskStep<A, I>((draft, mask) => ({
      op: "maskOr",
      a: draft.mask(a),
      b: draft.mask(b),
      mask,
    }));
  }

  /** Computes a mask that is set where `a` is clear. */
  not(a: M) {
    return this.#maskStep<A, I>((draft, mask) => ({ op: "maskNot", a: draft.mask(a), mask }));
  }

  /**
   * Reads a mask from a side input of packed bits: one bit for each element, lowest bit first,
   * as `storeMask` writes them.
   */
  loadMask<N extends string>(bits: SideInput<N>) {
    return this.#maskStep<A, I & { [K in N]: "u8" }>((draft, mask) => ({
      op: "loadMask",
      input: draft.input(bits.name, "u8"),
      mask,
    }));
  }

  /** Keeps the elements where `mask` is set, and replaces the others with `otherwise`. */
  select<V extends Operand>(mask: M, otherwise: V) {
    return this.#step<D, A | ArgOf<V>, I & InputOf<V, D>, M>((draft) =>
      draft.step({ op: "select", mask: draft.mask(mask), otherwise: draft.operand(otherwise) }),
    );
  }

  /**
   * Drops the elements where `mask` isn't set. Later steps run on the kept elements only, so they
   * can't use side inputs or masks. A run still needs an output with room for every element the
   * plan reads, and it can overwrite the part of the output after the elements it kept.
   */
  compact(mask: M) {
    return this.#step<D, A, I, M>((draft) => draft.step({ op: "compact", mask: draft.mask(mask) }));
  }

  /** Writes the elements to a typed array. */
  store(options: ByteOrder = {}): Plan<In, RunArgs<A, I>, Arrays[D]> {
    const state = this.#state;

    return compile(
      state,
      { to: "store", ...options },
      [{ name: "out", dtype: state.dtype }],
      "array",
    );
  }

  /**
   * Writes one run of elements into each record of `out` and leaves the records' other bytes
   * unchanged. `out` is required, and `run` returns it.
   */
  storeRuns<const R extends Runs>(
    runs: R,
    options: ByteOrder = {},
  ): RecordsPlan<In, RunArgs<A | ArgOf<R[keyof Runs]>, I>> {
    const draft = new Draft(this.#state);
    const sink = { to: "storeRuns", runs: draft.runs(runs), ...options };

    return compile(draft.done(), sink, [{ name: "out", dtype: "u8" }], "records");
  }

  /** Writes `mask` as packed bits: one bit for each element, lowest bit first. */
  storeMask(mask: M): Plan<In, RunArgs<A, I>, Uint8Array> {
    const draft = new Draft(this.#state);

    return compile(
      this.#state,
      { to: "storeMask", mask: draft.mask(mask) },
      [{ name: "out", dtype: "u8" }],
      "bits",
    );
  }

  /**
   * Splits the stream into windows of `length` elements for the reducers that follow. The last
   * window can be shorter. Without `per`, the whole stream is one window.
   */
  per<V extends Scalar>(length: V): Stream<D, A | ArgOf<V>, I, M, In> {
    const draft = new Draft(this.#state);
    const per = draft.scalar(length);

    return new Stream({ ...draft.done(), per });
  }

  /**
   * Applies every reducer to each window. Each reducer writes one value per window to its own
   * array. `run` takes and returns an object of those arrays, keyed by reducer name.
   */
  reduce<R extends Record<string, Reducer<M>>>(
    reducers: R,
  ): Plan<
    In,
    RunArgs<A, I>,
    { [K in keyof R]: ReducedArray<R[K], D> },
    { [K in keyof R]?: ReducedArray<R[K], D> }
  > {
    return this.#reduce(reducers, "arrays");
  }

  /**
   * Adds up each window. Integers wrap. A float sum can differ in its last bits from the sum that
   * a sequential loop computes.
   */
  sum(): Plan<In, RunArgs<A, I>, Arrays[D]> {
    return this.#reduce({ out: "sum" }, "array");
  }

  /** Finds the smallest element of each window, skipping NaN. */
  min(): Plan<In, RunArgs<A, I>, Arrays[D]> {
    return this.#reduce({ out: "min" }, "array");
  }

  /** Finds the largest element of each window, skipping NaN. */
  max(): Plan<In, RunArgs<A, I>, Arrays[D]> {
    return this.#reduce({ out: "max" }, "array");
  }

  #reduce<P>(reducers: Record<string, Reducer<string>>, mode: Mode): P {
    const state = this.#state;
    const draft = new Draft(state);
    const names = Object.keys(reducers);
    const sink = {
      to: "reduce",
      per: state.per,
      reducers: names.map((name) => {
        const reducer = reducers[name]!;

        if (typeof reducer === "string") {
          return { reduce: "value", kind: reducer };
        }

        if ("clmulFold" in reducer) {
          // Writes the constants as hexadecimal strings, because JSON numbers lose bits above 2^53.
          return {
            reduce: "clmulFold",
            k: reducer.clmulFold.map((k) => {
              if (typeof k !== "bigint" || k < 0n || k >= 1n << 64n) {
                throw new RangeError(`the clmulFold constant ${k} must be a bigint below 2^64`);
              }

              return k.toString(16);
            }),
          };
        }

        return "any" in reducer
          ? { reduce: "any", mask: draft.mask(reducer.any) }
          : { reduce: "value", kind: reducer.kind, mask: draft.mask(reducer.where) };
      }),
    };
    const outs = names.map((name) => {
      const reducer = reducers[name]!;
      if (typeof reducer === "object" && "clmulFold" in reducer) {
        return { name, dtype: "u8" as const, width: 16 };
      }

      const any = typeof reducer === "object" && "any" in reducer;

      return { name, dtype: any ? ("u8" as const) : state.dtype };
    });

    return compile(state, sink, outs, mode);
  }
}

/** Starts a plan. Call `load` or `loadRuns` on the result to choose what the plan reads. */
export function plan() {
  return {
    /** Reads the whole input as elements of `dtype`. The input can also be raw bytes. */
    load<D extends DType>(
      dtype: D,
      options: ByteOrder = {},
    ): Stream<D, never, unknown, never, Arrays[D] | Uint8Array> {
      return new Stream({
        source: { from: "load", dtype, ...options },
        dtype,
        steps: [],
        args: [],
        inputs: [],
        masks: [],
      });
    },

    /**
     * Reads one run of `dtype` elements from each fixed-size record of the input. With `records`,
     * the plan reads that many records. Without it, the plan reads every whole record.
     */
    loadRuns<D extends DType, const L extends Runs, R extends Scalar = never>(
      dtype: D,
      runs: L,
      options: ByteOrder & { records?: R } = {},
    ): Stream<D, ArgOf<L[keyof Runs]> | ArgOf<R>, unknown, never, Uint8Array> {
      const empty: State = { source: {}, dtype, steps: [], args: [], inputs: [], masks: [] };
      const draft = new Draft(empty);
      const { records, ...order } = options;
      const source = {
        from: "loadRuns",
        dtype,
        runs: draft.runs(runs),
        records: records === undefined ? undefined : draft.scalar(records),
        ...order,
      };

      return new Stream({ ...empty, source, args: draft.args });
    },
  };
}
